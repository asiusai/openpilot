#!/usr/bin/env python3
"""Run a driving model and the driver monitoring model on the Hexagon DSP: the small or the big driving model, as DragonDrivingBackend selects.

One process owns the DSP session and the loaded models from the manager start. modeld and dmonitoringmodeld connect for each drive.
Between drives it stops when the selection changes, or when the download of the big model is complete. The manager then starts it again.
"""
import contextlib
import mmap
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import npu_models
from openpilot.selfdrive.modeld.dragon_backend import backend, npu_program
from openpilot.selfdrive.modeld.fastrpc import Session, SharedMemory, block_signals

ADDRESS = '\0hexagond-{}' + os.environ.get('OPENPILOT_PREFIX', '')
RUN, RESET = b'r', b'0'


class Arrays:
  """Named arrays in one shared buffer. The image is first, because the DSP maps it."""
  def __init__(self, **shapes):
    self.shapes = {name: (np.dtype(dtype), shape) for name, (dtype, *shape) in shapes.items()}
    self.size = sum(dtype.itemsize * int(np.prod(shape)) for dtype, shape in self.shapes.values())

  def views(self, memory):
    views, offset = {}, 0
    for name, (dtype, shape) in self.shapes.items():
      views[name] = np.frombuffer(memory, dtype, int(np.prod(shape)), offset).reshape(shape)
      offset += views[name].nbytes
    return views


DRIVING = Arrays(pixels=('u1', 2, 6, 128, 256), desire=('f4', 8), traffic_convention=('f4', 2), action_t=('f4', 2), out=('f4', 2580))
BIG_DRIVING = Arrays(pixels=('u1', 2, 6, 128, 256), desire=('f4', 8), traffic_convention=('f4', 2), action_t=('f4', 2), out=('f4', 2066))
# The camera image, then the structure Camera of the DSP program. columns: the camera pixel of each model pixel, minus the base
# of its 128 pixels. rows: the line of the image for each model line, or -1 outside of the camera image.
MONITORING = Arrays(pixels=('u1', 760, 1408), columns=('u1', 12, 128), base=('i4', 12), rows=('i4', 960),
                    stop=('i4', 1), stride=('i4', 1), calib=('f4', 3), out=('f4', 553))


class HexagonModel:
  """One loaded model on the DSP."""
  def __init__(self, session, handle, arrays, model, load, run, start):
    self.session, self.handle, self.methods = session, handle, (run, start)
    self.memory = SharedMemory(arrays.size)
    self.views = arrays.views(self.memory.map)
    self.image = (self.memory, 0, self.views['pixels'].nbytes)
    self.times = bytearray(384)         # microseconds after each step
    for i in range(0, len(model), 1 << 20):
      session.invoke(handle, load, [bytearray(struct.pack('II', len(model), i)), bytearray(model[i:i + (1 << 20)])])

  def start(self):
    """Reserve the matrix engine with its clocks, and empty the histories of this model."""
    self.session.invoke(self.handle, self.methods[1])

  def idle(self):
    """Work for the pause after a frame"""

  def invoke(self, inputs, out):
    self.session.invoke(self.handle, self.methods[0], [inputs, self.image], [self.views['out'] if out is None else out, self.times])


class HexagonDriving(HexagonModel):
  def run(self, tensor=0, out=None):
    """tensor: return the result of this step instead, for tests."""
    v = self.views
    self.invoke(bytearray(struct.pack('i', tensor) + v['desire'].tobytes() + v['traffic_convention'].tobytes() + v['action_t'].tobytes()), out)


class HexagonBigDriving(HexagonModel):
  """The transformers see nine frames. Eight of them are known before the next image arrives."""
  PREPARE = 9
  waiting = False

  def run(self, tensor=0, out=None, part=0):
    """tensor, part: return the result of this step instead, for tests."""
    v = self.views
    self.invoke(bytearray(struct.pack('ii', tensor, part) + v['desire'].tobytes() + v['traffic_convention'].tobytes() + v['action_t'].tobytes()), out)
    self.waiting = True

  def idle(self):
    """Compute the known part of the next frame. A frame without it takes 2 ms longer, and gives the same result."""
    if self.waiting:
      self.waiting = False
      self.session.invoke(self.handle, self.PREPARE)


class HexagonMonitoring(HexagonModel):
  def run(self, tensor=0, out=None):
    self.views['stop'][0] = tensor
    self.invoke(bytearray(b''.join(v.tobytes() for name, v in self.views.items() if name not in ('pixels', 'out'))), out)


class Hexagon:
  """The DSP program. Both models share its matrix engine. big: the program of the big driving model"""
  STOP = 5

  def __init__(self, shell, program, entry, driving, monitoring, big=False):
    self.session, self.handle = Session(shell), None
    try:
      self.handle = self.session.open('model.so', program, entry)
      self.driving = (HexagonBigDriving if big else HexagonDriving)(self.session, self.handle, BIG_DRIVING if big else DRIVING, driving, 2, 3, 4)
      self.monitoring = HexagonMonitoring(self.session, self.handle, MONITORING, monitoring, 6, 8, 7)
    except BaseException:
      self.close()
      raise

  def stop(self):
    """Release the engine and its clocks."""
    self.session.invoke(self.handle, self.STOP)

  def close(self):
    if self.handle is not None:
      self.session.close_program(self.handle)
    self.session.close()


class HexagonClient:
  """The connection of a daemon to its model. A new connection starts with empty histories.
  arrays: the buffers of each model that hexagond can load, by the hash of the model file. model_sha256 is the loaded one."""
  def __init__(self, name, arrays, timeout=20.):
    end = time.monotonic() + timeout
    while True:
      self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
      try:
        self.socket.settimeout(timeout)
        self.socket.connect(ADDRESS.format(name))
        break
      except ConnectionRefusedError:
        self.socket.close()
        if time.monotonic() > end:
          raise
        time.sleep(.05)
    loaded, descriptors, _, _ = socket.recv_fds(self.socket, 128, 1)
    self.model_sha256 = loaded.decode()
    if self.model_sha256 not in arrays:
      raise ValueError('hexagond loaded a different model. Restart openpilot')
    self.memory = mmap.mmap(descriptors[0], arrays[self.model_sha256].size)
    os.close(descriptors[0])
    self.views = arrays[self.model_sha256].views(self.memory)
    self.socket.settimeout(1.)

  def close(self):
    self.socket.close()

  def call(self, command):
    self.socket.send(command)
    if self.socket.recv(1) != command:
      raise ConnectionError('hexagond stopped')

  def run(self):
    self.call(RUN)

  def reset(self):
    self.call(RESET)


class Service:
  """A model with its listener and at most one client."""
  def __init__(self, name, model, model_sha256):
    self.model, self.model_sha256 = model, model_sha256
    self.connection: socket.socket | None = None
    self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    self.listener.bind(ADDRESS.format(name))
    self.listener.listen(1)

  @property
  def source(self):
    return self.connection or self.listener

  def close(self):
    for s in (self.connection, self.listener):
      if s is not None:
        s.close()

  def accept(self):
    self.connection, _ = self.listener.accept()
    self.model.start()
    socket.send_fds(self.connection, [self.model_sha256.encode()], [self.model.memory.fd])

  def answer(self, connection):
    command = connection.recv(1)
    if command == RUN:
      self.model.run()
    elif command == RESET:
      self.model.start()
    else:
      raise ConnectionError('the client stopped')
    connection.send(command)

  def step(self):
    """Accept a client, or answer one command."""
    try:
      if self.connection is None:
        self.accept()
      else:
        self.answer(self.connection)
    except ConnectionError:
      if self.connection is not None:
        self.connection.close()
      self.connection = None


def wait(services, timeout=None):
  """The first service with work, or None after the timeout. The driving model goes first. Without work, the models can prepare the next frame."""
  sources = [s.source for s in services]
  ready, _, _ = select.select(sources, [], [], 0)
  if not ready:
    for service in services:
      if service.connection is not None:
        service.model.idle()
    ready, _, _ = select.select(sources, [], [], timeout)
  return next((s for s in services if s.source in ready), None)


def serve(services):
  """Serve until no client is left."""
  configured = False
  service = wait(services)
  while True:
    if service.connection is not None and not configured:
      # The daemons wait on this core while a model runs. It is offline while the car is parked: try again with the next command.
      with contextlib.suppress(OSError):
        config_realtime_process(7, 54)
        configured = True
    service.step()
    if all(s.connection is None for s in services):
      return
    service = wait(services)


class Download:
  """The missing model files for the selected backend, in the background. After a failure it starts again after a minute."""
  def __init__(self):
    self.process: subprocess.Popen | None = None
    self.failed = -60.

  def poll(self):
    if self.process is not None and self.process.poll() is not None:
      if self.process.returncode:
        cloudlog.warning(f'The download of the NPU models stopped with {self.process.returncode}')
        self.failed = time.monotonic()
      self.process = None
    if self.process is None and time.monotonic() - self.failed > 60:
      self.process = subprocess.Popen([sys.executable, npu_models.__file__, '--background'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  def stop(self):
    if self.process is not None:
      self.process.terminate()
      self.process.wait()


def load(models, big):
  """The DSP program with the driving model and driver monitoring, and the descriptions of both. Block the signals around it."""
  files = [npu_models.npu_model(models, name) for name in ('big' if big else 'driving', 'monitoring')]
  shell, program, entry = npu_program(models, big)
  with files[0][0].open('rb') as f, mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) as driving:
    hexagon = Hexagon(shell.read_bytes(), program.read_bytes(), entry, driving, files[1][0].read_bytes(), big)
  return hexagon, [info for _, info in files]


def stop(*_):
  raise KeyboardInterrupt


def main():
  for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, stop)
  models, params, download = Path(__file__).parent / 'models', Params(), Download()
  path = npu_models.model_path('big', models)
  hexagon, services, failed, selected = None, [], False, None
  try:
    # GPU: both models run on the GPU. Without the files of the small models they also do, until the download is complete.
    while (selected := backend(params)) == 'GPU' or not npu_models.present(npu_models.SMALL, models):
      if selected != 'GPU':
        download.poll()
      time.sleep(2)
    big = selected == 'BIG_NPU' and path.is_file()
    with block_signals():
      try:
        hexagon, infos = load(models, big)
      except (OSError, ValueError):
        if not big:
          raise
        # A wrong file is deleted and comes again. Without memory on the DSP the big model must wait for the next boot.
        cloudlog.exception('hexagond cannot load the big driving model: the small one drives')
        failed = path.is_file()
        hexagon, infos = load(models, big := False)
    npu_models.remove_older(models)
    services = [Service(name, model, info['model_sha256'])
                for name, model, info in zip(('driving', 'monitoring'), (hexagon.driving, hexagon.monitoring), infos, strict=True)]
    cloudlog.info(f'hexagond loaded the {"big" if big else "small"} driving model and the driver monitoring model for {selected}')
    while True:
      if wait(services, 2.) is None:
        # Between drives: stop for a new selection, or for the complete download of the big model.
        if backend(params) != selected or (selected == 'BIG_NPU' and not big and not failed and path.is_file()):
          break
        if selected == 'BIG_NPU' and not big and not failed:
          download.poll()
        continue
      # msgq signals and a stop request wait until the clients disconnect.
      with block_signals():
        serve(services)
        hexagon.stop()
  except KeyboardInterrupt:
    pass
  finally:
    if backend(params) != selected:
      download.stop()
    for service in services:
      service.close()
    if hexagon is not None:
      with block_signals():
        hexagon.close()


if __name__ == '__main__':
  main()
