"""vamosd access: device keys over the program socket, and read-only vamosd state (paired apps, Bluetooth pairing).

The program never reads the device root secret. vamosd signs and unwraps for it (VamOS docs/vamosd.md, "Device keys").
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import socket
import threading
import time
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from openpilot.system.asius.identity import is_identity
from openpilot.system.asius.session import b64, unb64

AUTHORIZED_APPS = Path(os.environ.get("VAMOS_DATA", "/data/vamos")) / "authorized-apps.json"
PAIRING = Path(os.environ.get("VAMOSD_RUN", "/run/vamos/vamosd")) / "pairing"
AGENT_SOCKET = os.environ.get("VAMOSD_SOCKET", "/run/vamos/vamosd/vamosd.sock")
PROTOCOL = 1  # program socket protocol (VamOS docs/vamosd.md)
CONNECT_TIMEOUT_S = 30.
REQUEST_TIMEOUT_S = 10.
CONFIRM_SECONDS = 60.
ANNOUNCEMENTS = ('started', 'success', 'failed', 'busy')


def wall_time() -> float:
  return time.time()  # noqa: TID251


def decode_storage_public_key(value: str):
  from openpilot.system.asius import xwing
  if not isinstance(value, str) or len(value) != 1622:
    raise ValueError('Invalid recording public key')
  return xwing.PublicKey(unb64(value))


_LEGACY_ROLES = {
  "write": {"storage": True, "read": True, "write": True},
  "read": {"storage": True, "read": True, "write": False},
  "storage": {"storage": True, "read": False, "write": False},
}


def _stored_permissions(app: dict[str, Any]) -> dict[str, bool]:
  raw = app.get("permissions")
  if isinstance(raw, dict) and set(raw).issubset(("storage", "read", "write")) and all(isinstance(v, bool) for v in raw.values()):
    write = bool(raw.get("write", False))
    read = bool(raw.get("read", False)) or write
    storage = bool(raw.get("storage", False))
    if storage or read or write:
      return {"storage": storage, "read": read, "write": write}
  legacy = app.get("role")
  return dict(_LEGACY_ROLES.get(legacy, _LEGACY_ROLES["write"]) if isinstance(legacy, str) else _LEGACY_ROLES["write"])


# Storage uploads read the paired apps for each file. Validate the stored keys once per file version.
_cache: tuple[tuple[int, int, int] | None, dict[str, dict[str, Any]]] | None = None


def load_authorized_apps() -> dict[str, dict[str, Any]]:
  global _cache
  try:
    stat = AUTHORIZED_APPS.stat()
    version = (stat.st_ino, stat.st_ctime_ns, stat.st_size)
  except FileNotFoundError:
    return {}
  now = wall_time()
  if _cache is not None and _cache[0] == version:
    return {
      key: {**record, "permissions": dict(record["permissions"])}
      for key, record in _cache[1].items()
      if not (isinstance(record.get("expiresAt"), int) and now >= record["expiresAt"])
    }
  try:
    raw = json.loads(AUTHORIZED_APPS.read_bytes())
  except (OSError, ValueError):
    return {}
  apps: dict[str, dict[str, Any]] = {}
  for public_key, app in (raw.items() if isinstance(raw, dict) else ()):
    if not is_identity(public_key) or not isinstance(app, dict):
      continue
    record: dict[str, Any] = {"publicKey": public_key}
    if isinstance(app.get("storagePublicKey"), str):
      try:
        decode_storage_public_key(app["storagePublicKey"])
      except ValueError:
        continue
      record["storagePublicKey"] = app["storagePublicKey"]
    if isinstance(app.get("label"), str):
      record["label"] = app["label"]
    if isinstance(app.get("createdAt"), (int, float)) and not isinstance(app.get("createdAt"), bool):
      record["createdAt"] = int(app["createdAt"])
    raw_expires = app.get("expiresAt")
    if isinstance(raw_expires, (int, float)) and not isinstance(raw_expires, bool) and int(raw_expires) > 0:
      record["expiresAt"] = int(raw_expires)
    record["permissions"] = _stored_permissions(app)
    apps[public_key] = record
  _cache = (version, apps)
  return {
    key: {**record, "permissions": dict(record["permissions"])}
    for key, record in apps.items()
    if not (isinstance(record.get("expiresAt"), int) and now >= record["expiresAt"])
  }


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


def read_confirmation(root: Path = PAIRING, now: float | None = None) -> dict | None:
  try:
    value = json.loads((root / 'status.json').read_text())
    now = time.monotonic() if now is None else now
    if (value['phase'] == 'confirm' and math.isfinite(value['expires']) and
        value['created'] <= now < value['expires'] <= value['created'] + CONFIRM_SECONDS):
      return value
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return None


def read_announcement(root: Path = PAIRING, now: float | None = None) -> dict | None:
  try:
    value = json.loads((root / 'speech.json').read_text())
    now = time.monotonic() if now is None else now
    if value['outcome'] in ANNOUNCEMENTS and value['created'] <= now < value['expires'] <= value['created'] + 8.:
      return value
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return None


_pairing_empty_cache: tuple[Path, int, int] | None = None


def pairing_sound_active(root: Path = PAIRING, now: float | None = None) -> bool:
  """Check for active pairing confirmation or speech without opening missing files at 10 Hz."""
  global _pairing_empty_cache
  try:
    st = os.stat(root)
  except OSError:
    _pairing_empty_cache = None
    return False
  key = (root, st.st_ino, st.st_mtime_ns)
  if _pairing_empty_cache == key:
    return False
  if read_confirmation(root, now) is not None or read_announcement(root, now) is not None:
    _pairing_empty_cache = None
    return True
  # Cache only when neither status.json nor speech.json exists; creating either updates root's mtime.
  if not (root / 'status.json').exists() and not (root / 'speech.json').exists():
    _pairing_empty_cache = key
  else:
    _pairing_empty_cache = None
  return False
