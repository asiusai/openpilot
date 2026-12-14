"""Run programs on the Hexagon DSP through the Linux FastRPC driver, without Qualcomm user libraries."""
import ctypes
import fcntl
import mmap
import os
import signal
import struct
import threading
import time
from contextlib import contextmanager

import numpy as np


def _iowr(nr, size):
  return 3 << 30 | size << 16 | ord('R') << 8 | nr


INVOKE, CREATE, MMAP, MUNMAP = _iowr(3, 16), _iowr(5, 24), _iowr(6, 32), _iowr(7, 16)
DMA_HEAP_ALLOC = 0xc0184800
UNSIGNED_PROCESS = 1 << 3
# Fixed handles and methods of the DSP process shell
LOADER, LISTENER, PROCESS = 0, 3, 4
LOADER_OPEN, LOADER_CLOSE, LISTENER_NEXT, LISTENER_INIT, PROCESS_EXIT = 0, 1, 4, 3, 2
# Our handles for the interfaces that the DSP calls
FILES, MEMORY = 0x101, 0x102
MESSAGE_SIZE = 1 << 16


@contextmanager
def block_signals():
  """The kernel cannot resume an interrupted call: it sends the call to the DSP again and never frees the session memory."""
  previous = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
  try:
    yield
  finally:
    signal.pthread_sigmask(signal.SIG_SETMASK, previous)


class Argument(ctypes.Structure):
  _fields_ = [('address', ctypes.c_uint64), ('length', ctypes.c_uint64), ('fd', ctypes.c_int32), ('attributes', ctypes.c_uint32)]


class SharedMemory:
  """A DMA buffer. The DSP maps it instead of a copy."""
  def __init__(self, size):
    self.size = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
    with open('/dev/dma_heap/system', 'r+b', buffering=0) as heap:
      request = bytearray(struct.pack('=QIIQ', self.size, 0, os.O_RDWR | os.O_CLOEXEC, 0))
      fcntl.ioctl(heap, DMA_HEAP_ALLOC, request, True)
    self.fd = struct.unpack('=QIIQ', request)[1]
    self._closed = False
    try:
      self.map = mmap.mmap(self.fd, self.size)
      self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
    except BaseException:
      os.close(self.fd)
      self.fd = -1
      self._closed = True
      raise

  def close(self):
    if not self._closed:
      self._closed = True
      self.map.close()
    if self.fd >= 0:
      os.close(self.fd)
      self.fd = -1


class Session:
  """One DSP process. shell is the content of fastrpc_shell_unsigned_3."""
  def __init__(self, shell):
    self.files: dict[int, tuple[bytes, int]] = {}
    self.images: dict[str, bytes] = {}
    self.fd = os.open('/dev/fastrpc-cdsp', os.O_RDWR | os.O_CLOEXEC)
    self._shell_memory: SharedMemory | None = None
    try:
      self._shell_memory = SharedMemory(len(shell))
      self._shell_memory.map[:len(shell)] = shell
      with block_signals():
        fcntl.ioctl(self.fd, CREATE, struct.pack('=IiIIQ', len(shell), self._shell_memory.fd, UNSIGNED_PROCESS, 0, self._shell_memory.address))
        self.invoke(LISTENER, LISTENER_INIT)
        self.listener = threading.Thread(target=self.listen, daemon=True)
        self.listener.start()
    except BaseException:
      if self._shell_memory is not None:
        self._shell_memory.close()
        self._shell_memory = None
      if self.fd >= 0:
        os.close(self.fd)
        self.fd = -1
      raise

  def invoke(self, handle, method, ins=(), outs=()):
    """An argument is a writable buffer, or (shared memory, offset, size)."""
    arguments = (Argument * max(1, len(ins) + len(outs)))()
    views = []
    for argument, value in zip(arguments, [*ins, *outs], strict=False):
      if isinstance(value, tuple):
        memory, offset, size = value
        argument.address, argument.length, argument.fd = memory.address + offset, size, memory.fd
      else:
        views.append(np.frombuffer(value, np.uint8))
        argument.address, argument.length, argument.fd = views[-1].ctypes.data, views[-1].nbytes, -1
    scalars = method << 24 | len(ins) << 16 | len(outs) << 8
    # ioctl returns the DSP status only for a mutable request.
    status = fcntl.ioctl(self.fd, INVOKE, bytearray(struct.pack('=IIQ', handle, scalars, ctypes.addressof(arguments))))
    if status:
      raise OSError(f'DSP method {handle:#x}.{method} returned {status:#x}')

  def open(self, name, image, entry):
    """Load a DSP program and return its handle."""
    self.images[name] = image
    uri = f'file:///{name}?{entry}&_modver=1.0&_dom=cdsp\0'.encode()
    result, message = bytearray(8), bytearray(255)
    self.invoke(LOADER, LOADER_OPEN, [bytearray(struct.pack('II', len(uri), len(message))), bytearray(uri)], [result, message])
    handle, status = struct.unpack('Ii', result)
    if status:
      raise OSError(f'The DSP cannot load {name}: {status:#x} {message.split(bytes(1))[0].decode(errors="replace")}')
    return handle

  def close_program(self, handle):
    self.invoke(LOADER, LOADER_CLOSE, [bytearray(struct.pack('II', handle, 255))], [bytearray(4), bytearray(255)])

  def close(self):
    """The DSP can freeze when the kernel releases a process that still exits. End the process first, and wait."""
    if self.fd >= 0:
      try:
        self.invoke(PROCESS, PROCESS_EXIT)
      except OSError:
        pass  # The call ends with its process.
      self.listener.join(2)
      time.sleep(.1)
      os.close(self.fd)
      self.fd = -1
    if self._shell_memory is not None:
      self._shell_memory.close()
      self._shell_memory = None

  def listen(self):
    """Serve the calls of the DSP process: its loader reads files and requests memory."""
    context, status, reply = 0, 0xffffffff, b''
    header, message = bytearray(16), bytearray(MESSAGE_SIZE)
    while True:
      request = bytearray(struct.pack('4I', context, status, len(reply), len(message)))
      try:
        self.invoke(LISTENER, LISTENER_NEXT, [request, bytearray(reply)], [header, message])
      except OSError:
        return  # The process ended.
      context, handle, scalars, _ = struct.unpack('4I', header)
      ins, sizes, at = [], [], 0
      for _ in range(scalars >> 16 & 255):
        size, = struct.unpack_from('I', message, at)
        start = at + 4 + 7 & ~7
        ins.append(bytes(message[start:start + size]))
        at = start + size
      for _ in range(scalars >> 8 & 255):
        sizes.append(struct.unpack_from('I', message, at)[0])
        at += 4
      try:
        outs = self.serve(handle, scalars >> 24 & 31, ins)
        status = 0
      except (OSError, KeyError, NotImplementedError):
        outs, status = [], 1
      packed = bytearray()
      for size, value in zip(sizes, outs, strict=False):
        packed += struct.pack('I', size)
        packed += bytes(-len(packed) % 8) + value[:size].ljust(size, b'\0')
      reply = bytes(packed)

  def serve(self, handle, method, ins):
    if (handle, method) == (0, 0):     # open an interface
      return [struct.pack('Ii', {b'apps_std': FILES, b'apps_mem': MEMORY}[ins[1].split(b'\0')[0]], 0), b'']
    if (handle, method) == (0, 1):     # close an interface
      return [bytes(4), b'']
    if (handle, method) == (FILES, 19):  # open a file from a search path
      file = max(self.files, default=100) + 1
      self.files[file] = (self.images[ins[3].split(b'\0')[0].decode()], 0)
      return [struct.pack('I', file)]
    if (handle, method) == (FILES, 3):   # close
      del self.files[struct.unpack_from('I', ins[0])[0]]
      return []
    if (handle, method) == (FILES, 4):   # read
      file, size = struct.unpack_from('II', ins[0])
      image, at = self.files[file]
      data = image[at:at + size]
      self.files[file] = (image, at + len(data))
      return [struct.pack('II', len(data), len(data) < size), data]
    if (handle, method) == (FILES, 9):   # seek
      file, offset, origin = struct.unpack_from('IiI', ins[0])
      image, at = self.files[file]
      self.files[file] = (image, offset + (0, at, len(image))[origin])
      return []
    if (handle, method) == (FILES, 10):  # size
      return [struct.pack('Q', len(self.files[struct.unpack_from('I', ins[0])[0]][0]))]
    if (handle, method) == (MEMORY, 2):  # map more memory
      _, _, flags, _, _, size = struct.unpack_from('iIIIQq', ins[0])
      request = bytearray(struct.pack('=iIQQQ', -1, flags, 0, size, 0))
      fcntl.ioctl(self.fd, MMAP, request, True)
      return [struct.pack('QQ', 0, struct.unpack('=iIQQQ', request)[4])]
    if (handle, method) == (MEMORY, 3):  # unmap
      fcntl.ioctl(self.fd, MUNMAP, ins[0][:16])
      return []
    raise NotImplementedError
