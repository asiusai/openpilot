#!/usr/bin/env python3
"""Run the small driving model and the driver monitoring model on the Hexagon DSP.

One process owns the DSP session and the loaded models from the manager start. modeld and dmonitoringmodeld connect for each drive.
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

from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.dragon_backend import npu_model, npu_program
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

  def invoke(self, inputs, out):
    self.session.invoke(self.handle, self.methods[0], [inputs, self.image], [self.views['out'] if out is None else out, self.times])


class HexagonDriving(HexagonModel):
  def run(self, tensor=0, out=None):
    """tensor: return the result of this step instead, for tests."""
    v = self.views
    self.invoke(bytearray(struct.pack('i', tensor) + v['desire'].tobytes() + v['traffic_convention'].tobytes() + v['action_t'].tobytes()), out)


class HexagonMonitoring(HexagonModel):
  def run(self, tensor=0, out=None):
    self.views['stop'][0] = tensor
    self.invoke(bytearray(b''.join(v.tobytes() for name, v in self.views.items() if name not in ('pixels', 'out'))), out)


class Hexagon:
  """The DSP program. Both models share its matrix engine."""
  STOP = 5

  def __init__(self, shell, program, driving, monitoring):
    self.session = Session(shell)
    self.handle = self.session.open('model.so', program, 'model_invoke')
    self.driving = HexagonDriving(self.session, self.handle, DRIVING, driving, 2, 3, 4)
    self.monitoring = HexagonMonitoring(self.session, self.handle, MONITORING, monitoring, 6, 8, 7)

  def stop(self):
    """Release the engine and its clocks."""
    self.session.invoke(self.handle, self.STOP)

  def close(self):
    self.session.close_program(self.handle)
    self.session.close()


class HexagonClient:
  """The connection of a daemon to its model. A new connection starts with empty histories."""
  def __init__(self, name, arrays, model_sha256, timeout=20.):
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
    if loaded.decode() != model_sha256:
      raise ValueError('hexagond loaded a different model. Restart openpilot')
    self.memory = mmap.mmap(descriptors[0], arrays.size)
    os.close(descriptors[0])
    self.views = arrays.views(self.memory)
    self.socket.settimeout(1.)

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


def wait(services):
  """The first service with work. The driving model goes first."""
  ready, _, _ = select.select([s.source for s in services], [], [])
  return next(s for s in services if s.source in ready)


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


def stop(*_):
  raise KeyboardInterrupt


def main():
  for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, stop)
  models = Path(__file__).parent / 'models'
  files = [npu_model(models, name) for name in ('driving', 'monitoring')]
  with block_signals():
    hexagon = Hexagon(*(path.read_bytes() for path in (*npu_program(models), *(path for path, _ in files))))
  try:
    services = [Service(name, model, info['model_sha256'])
                for name, model, (_, info) in zip(('driving', 'monitoring'), (hexagon.driving, hexagon.monitoring), files, strict=True)]
    cloudlog.info('hexagond loaded the driving and the driver monitoring model')
    while True:
      wait(services)
      # msgq signals and a stop request wait until the clients disconnect.
      with block_signals():
        serve(services)
        hexagon.stop()
  except KeyboardInterrupt:
    pass
  finally:
    with block_signals():
      hexagon.close()


if __name__ == '__main__':
  main()
