#!/usr/bin/env python3
"""Run a driving model and the driver monitoring model on the Hexagon DSP: the big driving model, or the small one when the param BigModel is off.

One process owns the DSP session and the loaded models from the manager start. modeld and dmonitoringmodeld connect for each drive.
Between drives it stops when BigModel changes. The manager then starts it again.
"""
import contextlib
import mmap
import os
import select
import signal
import socket
import struct
import time
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.npu import model_files
from openpilot.selfdrive.npu.fastrpc import Session, SharedMemory, block_signals

HERE = Path(__file__).resolve().parent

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
    self._closed = False
    self.views = arrays.views(self.memory.map)
    self.image = (self.memory, 0, self.views['pixels'].nbytes)
    self.times = bytearray(384)         # microseconds after each step
    try:
      for i in range(0, len(model), 1 << 20):
        session.invoke(handle, load, [bytearray(struct.pack('II', len(model), i)), model[i:i + (1 << 20)]])
    except BaseException:
      self.close()
      raise

  def close(self):
    self.views = {}
    self.image = None
    if not self._closed:
      self._closed = True
      self.memory.close()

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
    self.driving: HexagonModel | None = None
    self.monitoring: HexagonModel | None = None
    try:
      self.handle = self.session.open('model.so', program, entry)
      driving_bytes = driving() if callable(driving) else driving
      self.driving = (HexagonBigDriving if big else HexagonDriving)(self.session, self.handle, BIG_DRIVING if big else DRIVING, driving_bytes, 2, 3, 4)
      del driving_bytes
      monitoring_bytes = monitoring() if callable(monitoring) else monitoring
      self.monitoring = HexagonMonitoring(self.session, self.handle, MONITORING, monitoring_bytes, 6, 8, 7)
      del monitoring_bytes
    except BaseException:
      self.close()
      raise

  def stop(self):
    """Release the engine and its clocks."""
    self.session.invoke(self.handle, self.STOP)

  def close(self):
    for model in (self.driving, self.monitoring):
      if model is not None:
        model.close()
    self.driving = self.monitoring = None
    if self.handle is not None:
      with contextlib.suppress(OSError):
        self.session.close_program(self.handle)
      self.handle = None
    self.session.close()


class HexagonClient:
  """The connection of a daemon to its model. A new connection starts with empty histories.
  arrays: the buffers of each model that hexagond can load, by the hash of its DSP bytes. dsp_sha256 is the loaded one."""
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
    try:
      if not descriptors:
        raise ConnectionError('hexagond did not send a shared buffer')
      self.dsp_sha256 = loaded.decode()
      if self.dsp_sha256 not in arrays:
        raise ValueError('hexagond loaded a different model. Restart openpilot')
      self.memory = mmap.mmap(descriptors[0], arrays[self.dsp_sha256].size)
    except BaseException:
      for fd in descriptors:
        os.close(fd)
      self.socket.close()
      raise
    os.close(descriptors[0])
    self._closed = False
    self.views = arrays[self.dsp_sha256].views(self.memory)
    self.socket.settimeout(1.)

  def close(self):
    self.views = {}
    if not self._closed:
      self._closed = True
      self.memory.close()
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
  def __init__(self, name, model, dsp_sha256):
    self.model, self.dsp_sha256 = model, dsp_sha256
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
    connection, _ = self.listener.accept()
    if hasattr(socket, 'SO_PEERCRED'):
      _, uid, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
      if uid != os.getuid():
        connection.close()
        cloudlog.warning('Rejected hexagond client from unauthorized UID %d', uid)
        return
    self.connection = connection
    self.model.start()
    socket.send_fds(self.connection, [self.dsp_sha256.encode()], [self.model.memory.fd])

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


def npu_program(big=False):
  """Return the DSP shell, the DSP program for a driving model and driver monitoring, and its entry. Its source is next to it."""
  shell = HERE / 'models/fastrpc_shell_unsigned_3'
  return (shell, HERE / 'big/big.dsp', 'big_invoke') if big else (shell, HERE / 'dsp/model.dsp', 'model_invoke')


def load(big):
  """The DSP program with the driving model and driver monitoring, and the descriptions of both. Block the signals around it."""
  infos: list[dict] = []

  def load_bytes(name):
    data, info = model_files.npu_model(name)
    infos.append(info)
    return data

  shell, program, entry = npu_program(big)
  hexagon = Hexagon(shell.read_bytes(), program.read_bytes(), entry,
                    lambda: load_bytes('big' if big else 'driving'), lambda: load_bytes('monitoring'), big)
  return hexagon, infos


def stop(*_):
  raise KeyboardInterrupt


def main():
  for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, stop)
  params = Params()
  hexagon, services = None, []
  try:
    selected = big = params.get_bool('BigModel')
    with block_signals():
      try:
        hexagon, infos = load(big)
      except (OSError, ValueError):
        if not big:
          raise
        # Without memory on the DSP the big model must wait for the next boot.
        cloudlog.exception('hexagond cannot load the big driving model: the small one drives')
        hexagon, infos = load(big := False)
    services = [Service(name, model, info['dsp_sha256'])
                for name, model, info in zip(('driving', 'monitoring'), (hexagon.driving, hexagon.monitoring), infos, strict=True)]
    cloudlog.info(f'hexagond loaded the {"big" if big else "small"} driving model and the driver monitoring model')
    while True:
      if wait(services, 2.) is None:
        if params.get_bool('BigModel') != selected:         # between drives: stop for a new selection
          break
        continue
      # msgq signals and a stop request wait until the clients disconnect.
      with block_signals():
        serve(services)
        hexagon.stop()
  except KeyboardInterrupt:
    pass
  finally:
    for service in services:
      service.close()
    if hexagon is not None:
      with block_signals():
        hexagon.close()


if __name__ == '__main__':
  main()
