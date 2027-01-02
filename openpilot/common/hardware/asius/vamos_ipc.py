"""Shared framing and Unix socket helpers for VamOS binary hardware daemons."""
from __future__ import annotations

import socket
import struct

HDR = struct.Struct("<IHH")


def recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise OSError("vamos daemon closed connection")
    buf.extend(chunk)
  return bytes(buf)


def read_frame(sock: socket.socket, max_len: int = 256 * 1024) -> tuple[int, int, bytes]:
  plen, opcode, flags = HDR.unpack(recv_exact(sock, HDR.size))
  if plen > max_len:
    raise OSError(f"oversized vamos frame: {plen}")
  payload = recv_exact(sock, plen) if plen > 0 else b""
  return opcode, flags, payload


def connect_unix(path: str, timeout: float = 1.0) -> socket.socket:
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  try:
    sock.settimeout(timeout)
    sock.connect(path)
  except OSError:
    sock.close()
    raise
  return sock


class VamosRpcClient:
  def __init__(self, path: str, timeout: float = 1.0) -> None:
    self.path = path
    self.timeout = timeout
    self._sock: socket.socket | None = None

  def close(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None

  def rpc(self, op: int, payload: bytes = b"", flags: int = 0) -> bytes:
    frame = HDR.pack(len(payload), op, flags) + payload
    for attempt in range(2):
      try:
        if self._sock is None:
          self._sock = connect_unix(self.path, self.timeout)
        self._sock.sendall(frame)
        _, _, reply = read_frame(self._sock)
        return reply
      except OSError:
        self.close()
        if attempt:
          raise
    raise OSError(f"vamos daemon unreachable: {self.path}")
