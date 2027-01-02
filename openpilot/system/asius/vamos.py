"""vamosd access: device keys over the program socket, and read-only vamosd state (paired apps, Bluetooth pairing).

The program never reads the device root secret. vamosd signs and unwraps for it (VamOS docs/vamosd.md, "Device keys").
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import socket
import threading
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from openpilot.system.asius.session import b64, unb64

AGENT_SOCKET = os.environ.get("VAMOSD_SOCKET", "/run/vamos/vamosd/vamosd.sock")
PROTOCOL = 1  # program socket protocol (VamOS docs/vamosd.md)
CONNECT_TIMEOUT_S = 30.
REQUEST_TIMEOUT_S = 10.


def wall_time() -> float:
  return time.time()  # noqa: TID251


class AgentError(RuntimeError):
  pass


class DeviceKeys:
  """The device identity through the VamOS agent. One connection per process; requests are serialized."""

  def __init__(self, path: str = AGENT_SOCKET):
    self.path = path
    self.lock = threading.Lock()
    self.ids = itertools.count(1)
    self.file: Any = None
    self.device: dict[str, str] | None = None

  def _connect(self) -> None:
    deadline = time.monotonic() + CONNECT_TIMEOUT_S
    while True:
      sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      try:
        sock.settimeout(REQUEST_TIMEOUT_S)
        sock.connect(self.path)
        break
      except OSError:
        sock.close()
        if time.monotonic() >= deadline:
          raise AgentError("The VamOS agent is not running") from None
        time.sleep(0.5)
    self.file = sock.makefile("rwb")
    reply = self._exchange({"type": "hello", "protocol": PROTOCOL, "name": "openpilot", "methods": []}, "hello")
    device = reply.get("device")
    if not isinstance(device, dict) or not all(isinstance(device.get(k), str) for k in ("identity", "signingKey", "storageKey")):
      raise AgentError("The device identity is unavailable")
    self.device = device

  def _exchange(self, message: dict, reply_type: str, reply_id: int | None = None) -> dict:
    self.file.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
    self.file.flush()
    while True:
      line = self.file.readline()
      if not line:
        raise AgentError("The VamOS agent closed the connection")
      reply = json.loads(line)
      if reply.get("type") == "error":
        raise AgentError(str((reply.get("error") or {}).get("message", "Agent error")))
      if reply.get("type") == reply_type and reply.get("id") == reply_id:
        return reply

  def _close(self) -> None:
    if self.file is not None:
      try:
        self.file.close()
      except OSError:
        pass
    self.file = None

  def public(self) -> dict[str, str]:
    with self.lock:
      if self.file is None:
        try:
          self._connect()
        except (OSError, ValueError):
          self._close()
          raise
      assert self.device is not None
      return self.device

  def request(self, method: str, params: dict) -> dict:
    with self.lock:
      for attempt in range(2):
        try:
          if self.file is None:
            self._connect()
          request_id = next(self.ids)
          reply = self._exchange({"type": "request", "id": request_id, "method": method, "params": params}, "reply", request_id)
          break
        except (OSError, ValueError, AgentError):
          self._close()
          if attempt:
            raise
    if "error" in reply:
      raise AgentError(str((reply["error"] or {}).get("message", "Agent error")))
    return reply["result"]

  @property
  def identity(self) -> str:
    return self.public()["identity"]

  @property
  def signing_key(self) -> str:
    """base64url ML-DSA-65 public key"""
    return self.public()["signingKey"]

  @property
  def storage_key(self) -> str:
    """base64url X-Wing public key"""
    return self.public()["storageKey"]

  def authorization(self, method: str, url: str, body: bytes = b"") -> str:
    """`Authorization` value of one Asius API or storage request (API schema/request-proof.ts). `url` includes the query."""
    parts = urlsplit(url)
    request = {"aud": f"{parts.scheme}://{parts.netloc}", "method": method, "path": parts.path + (f"?{parts.query}" if parts.query else ""),
               "bodyHash": b64(hashlib.sha256(body).digest())}
    return self.request("sign", {"purpose": "request", "request": request})["authorization"]

  def sign_storage(self, purpose: str, document: dict) -> str:
    """base64url signature of a storage-access or storage-index document"""
    return self.request("sign", {"purpose": purpose, "document": document})["signature"]

  def unwrap_recording_key(self, key_id: str, grant: dict) -> bytes:
    return unb64(self.request("unwrapRecordingKey", {"keyId": key_id, "grant": grant})["key"])


@cache
def device_keys() -> DeviceKeys:
  return DeviceKeys()


WEBRTCD_DEMAND_PATH = Path(os.environ.get("ASIUS_WEBRTCD_DEMAND_PATH", "/dev/shm/asius_webrtc_demand"))
WEBRTCD_DEMAND_TTL_S = 90.0
WEBRTCD_IDLE_GRACE_S = 45.0


def touch_webrtcd_demand(ttl_s: float = WEBRTCD_DEMAND_TTL_S, path: Path | None = None) -> None:
  target = WEBRTCD_DEMAND_PATH if path is None else path
  tmp = target.with_suffix(".tmp")
  try:
    tmp.write_text(f"{time.monotonic() + ttl_s:.3f}\n")
    os.replace(tmp, target)
  except OSError:
    pass


def webrtcd_demand_active(path: Path | None = None) -> bool:
  target = WEBRTCD_DEMAND_PATH if path is None else path
  try:
    return time.monotonic() < float(target.read_text().strip())
  except (OSError, ValueError):
    return False


def vamos_request(method: str, params: dict, *, timeout: float = REQUEST_TIMEOUT_S,
                  on_progress: Callable[[dict], None] | None = None,
                  path: str | None = None) -> dict:
  """One-shot request over vamosd.sock with an optional per-call timeout and progress callback."""
  sock_path = path or AGENT_SOCKET
  deadline = time.monotonic() + CONNECT_TIMEOUT_S
  while True:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      sock.settimeout(timeout)
      sock.connect(sock_path)
      break
    except OSError:
      sock.close()
      if time.monotonic() >= deadline:
        raise AgentError("The VamOS agent is not running") from None
      time.sleep(0.5)

  stream = sock.makefile("rwb")
  try:
    def send(msg: dict) -> None:
      stream.write(json.dumps(msg, separators=(",", ":")).encode() + b"\n")
      stream.flush()

    send({"type": "hello", "protocol": PROTOCOL, "name": "openpilot", "methods": []})
    while True:
      line = stream.readline()
      if not line:
        raise AgentError("The VamOS agent closed the connection")
      reply = json.loads(line)
      if reply.get("type") == "error":
        raise AgentError(str((reply.get("error") or {}).get("message", "Agent error")))
      if reply.get("type") == "hello":
        break

    send({"type": "request", "id": 1, "method": method, "params": params})
    while True:
      line = stream.readline()
      if not line:
        raise AgentError("The VamOS agent closed the connection")
      reply = json.loads(line)
      kind = reply.get("type")
      if kind == "error":
        raise AgentError(str((reply.get("error") or {}).get("message", "Agent error")))
      if kind == "progress" and reply.get("id") == 1:
        if on_progress is not None:
          on_progress(reply)
        continue
      if kind == "reply" and reply.get("id") == 1:
        if "error" in reply:
          raise AgentError(str((reply["error"] or {}).get("message", "Agent error")))
        return reply.get("result") or {}
  except (OSError, ValueError) as e:
    raise AgentError(str(e)) from None
  finally:
    try:
      stream.close()
    except OSError:
      pass
    try:
      sock.close()
    except OSError:
      pass
