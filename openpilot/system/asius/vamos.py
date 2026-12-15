"""Read-only access to VamOS agent state: paired apps and Bluetooth pairing. The agent writes it (VamOS docs/agent.md)."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from openpilot.system.asius import xwing
from openpilot.system.asius.identity import get_device_private_key, is_identity
from openpilot.system.asius.session import b64, canonical, unb64

AUTHORIZED_APPS = Path(os.environ.get("VAMOS_DATA", "/data/vamos")) / "authorized-apps.json"
PAIRING = Path(os.environ.get("VAMOS_AGENT_RUN", "/run/vamos/agent")) / "pairing"
CONFIRM_SECONDS = 30.
# The agent announces 'busy' when a program holds the busy lock. Speech plays the old ignition clip for it.
ANNOUNCEMENTS = ('started', 'success', 'failed', 'ignition_on')


def wall_time() -> float:
  return time.time()  # noqa: TID251


def decode_storage_public_key(value: str) -> xwing.PublicKey:
  if not isinstance(value, str) or len(value) != 1622:
    raise ValueError('Invalid recording public key')
  return xwing.PublicKey(unb64(value))


# Storage uploads read the paired apps for each file. Validate the stored keys once per file version.
_cache: tuple[tuple[int, int, int] | None, dict[str, dict[str, str | int]]] | None = None


def load_authorized_apps() -> dict[str, dict[str, str | int]]:
  global _cache
  try:
    stat = AUTHORIZED_APPS.stat()
    version = (stat.st_ino, stat.st_ctime_ns, stat.st_size)
  except FileNotFoundError:
    return {}
  if _cache is not None and _cache[0] == version:
    return {key: dict(record) for key, record in _cache[1].items()}
  try:
    raw = json.loads(AUTHORIZED_APPS.read_bytes())
  except (OSError, ValueError):
    return {}
  apps: dict[str, dict[str, str | int]] = {}
  for public_key, app in (raw.items() if isinstance(raw, dict) else ()):
    if not is_identity(public_key) or not isinstance(app, dict):
      continue
    record: dict[str, str | int] = {"publicKey": public_key}
    if isinstance(app.get("storagePublicKey"), str):
      try:
        decode_storage_public_key(app["storagePublicKey"])
      except ValueError:
        continue
      record["storagePublicKey"] = app["storagePublicKey"]
    if isinstance(app.get("label"), str):
      record["label"] = app["label"]
    if isinstance(app.get("createdAt"), (int, float)):
      record["createdAt"] = int(app["createdAt"])
    apps[public_key] = record
  _cache = (version, apps)
  return {key: dict(record) for key, record in apps.items()}


def sign_jwt(payload: dict, expiry_seconds: int) -> str:
  now = int(wall_time())
  key = get_device_private_key()
  header = {"alg": "ML-DSA-65", "typ": "JWT", "key": b64(key.public_key().public_bytes_raw())}
  body = {**payload, "iat": now, "nbf": now, "exp": now + expiry_seconds}
  signed = f"{b64(canonical(header))}.{b64(canonical(body))}"
  return f"{signed}.{b64(key.sign(signed.encode()))}"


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
    if value.get('outcome') == 'busy':
      value['outcome'] = 'ignition_on'
    now = time.monotonic() if now is None else now
    if value['outcome'] in ANNOUNCEMENTS and value['created'] <= now < value['expires'] <= value['created'] + 8.:
      return value
  except (OSError, ValueError, KeyError, TypeError, AttributeError):
    pass
  return None
