import fcntl
from contextlib import contextmanager
import json
import os
import random
import ssl
import time

from openpilot.system.asius.pqc import verify_signature
from websocket import create_connection

from openpilot.common.hardware import HARDWARE
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.version import get_build_metadata
from openpilot.system.asius import pairing_invitation, xwing
from openpilot.system.asius.access_policy import require_ignition_off
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.identity import get_device_private_key, is_identity
from openpilot.system.asius.service_hosts import relay_url
from openpilot.system.asius.session import b64, canonical, unb64


APP_AUTHORIZED_KEYS_PARAM = "AppAuthorizedKeys"
PAIR_TOKEN_SECONDS = 300


def backoff(retries: int) -> int:
  return random.randrange(0, min(128, int(2 ** retries)))


def run_daemon(name: str, main) -> None:
  """Log context and crash reports for a daemon that the manager starts without a wrapper."""
  cloudlog.bind(daemon=name)
  bind_daemon_log()
  try:
    main()
  except KeyboardInterrupt:
    pass
  except Exception:
    cloudlog.exception("crash")
    raise


def bind_daemon_log(params: Params | None = None) -> None:
  params = params if params is not None else Params()
  build_metadata = get_build_metadata()
  cloudlog.bind_global(dongle_id=params.get("DongleId"),
                       version=build_metadata.openpilot.version,
                       origin=build_metadata.openpilot.git_normalized_origin,
                       branch=build_metadata.channel,
                       commit=build_metadata.openpilot.git_commit,
                       dirty=build_metadata.openpilot.is_dirty,
                       device=HARDWARE.get_device_type())

def wall_time() -> float:
  return time.time()  # noqa: TID251


def decode_storage_public_key(value: str) -> xwing.PublicKey:
  if not isinstance(value, str) or len(value) != 1622:
    raise ValueError('Invalid recording public key')
  return xwing.PublicKey(unb64(value))


# The relay room checks the authorized apps at each message, up to 100 times a second.
# Validate a stored value once; key validation (base58 and ML-KEM) cost relayd 10 % of a small core.
_authorized_cache: tuple[tuple[int, int, int] | None, dict[str, dict[str, str | int]]] | None = None


def authorized_apps_version(params: Params) -> tuple[int, int, int] | None:
  """Params replaces the file on each write: a new inode and change time."""
  try:
    stat = os.stat(params.get_param_path(APP_AUTHORIZED_KEYS_PARAM))
    return stat.st_ino, stat.st_ctime_ns, stat.st_size
  except FileNotFoundError:
    return None


def load_authorized_apps(*, strict: bool = False) -> dict[str, dict[str, str | int]]:
  global _authorized_cache
  try:
    params = Params()
    version = authorized_apps_version(params)
    if not strict and _authorized_cache is not None and _authorized_cache[0] == version:
      return {key: dict(record) for key, record in _authorized_cache[1].items()}
    raw_apps = params.get(APP_AUTHORIZED_KEYS_PARAM)
    if raw_apps is None:
      raw_apps = {}
    elif not isinstance(raw_apps, dict):
      raise ValueError("Invalid authorized apps storage")
    apps = {}
    for public_key, app in raw_apps.items():
      if not is_identity(public_key):
        continue
      record: dict[str, str | int] = {"publicKey": public_key}
      if isinstance(app, dict):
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
    _authorized_cache = (version, apps)
    return {key: dict(record) for key, record in apps.items()}
  except Exception:
    if strict:
      raise
    return {}


def save_authorized_apps(apps: dict[str, dict[str, str | int]]) -> None:
  Params().put(APP_AUTHORIZED_KEYS_PARAM, apps, block=True)


@contextmanager
def authorized_apps_lock():
  lock_dir = os.path.join(Paths.shm_path(), f"asius-{os.getuid()}")
  os.makedirs(lock_dir, mode=0o700, exist_ok=True)
  with os.fdopen(os.open(os.path.join(lock_dir, 'authorized-peers.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def authorize_app(public_key: str, storage_public_key: str, label: str | None = None) -> dict[str, str | int]:
  require_ignition_off()
  if not is_identity(public_key):
    raise ValueError("invalid app peer key")
  decode_storage_public_key(storage_public_key)
  if label is not None and (not isinstance(label, str) or len(label) > 80):
    raise ValueError("Invalid app label")
  with authorized_apps_lock():
    apps = load_authorized_apps(strict=True)
    app = apps.get(public_key, {"publicKey": public_key, "createdAt": int(wall_time())})
    app['storagePublicKey'] = storage_public_key
    if label:
      app["label"] = label
    apps[public_key] = app
    save_authorized_apps(apps)
    return app


def forget_app(public_key: str) -> bool:
  with authorized_apps_lock():
    apps = load_authorized_apps(strict=True)
    existed = public_key in apps
    apps.pop(public_key, None)
    if existed:
      save_authorized_apps(apps)
    return existed


def sign_jwt(payload: dict, expiry_seconds: int) -> str:
  now = int(wall_time())
  key = get_device_private_key()
  header = {"alg": "ML-DSA-65", "typ": "JWT", "key": b64(key.public_key().public_bytes_raw())}
  body = {**payload, "iat": now, "nbf": now, "exp": now + expiry_seconds}
  signed = f"{b64(canonical(header))}.{b64(canonical(body))}"
  return f"{signed}.{b64(key.sign(signed.encode()))}"


def pairing_url(recipient: str) -> str:
  token = sign_jwt({"type": "pair", "to": recipient, "jti": pairing_invitation.issue(recipient, PAIR_TOKEN_SECONDS)}, PAIR_TOKEN_SECONDS)
  return f"https://app.asius.ai/pair#token={token}"


def verify_pair_token(token: str | None, recipient: str) -> bool:
  try:
    if not isinstance(token, str) or len(token) > 16384:
      return False
    header, payload, signature = token.split('.')
    algorithm = json.loads(unb64(header))
    if algorithm.get('alg') != 'ML-DSA-65':
      return False
    verify_signature(recipient, unb64(algorithm['key']), unb64(signature), f"{header}.{payload}".encode())
    verified = json.loads(unb64(payload))
    return (verified.get("type") == "pair" and verified.get("to") == recipient and
            pairing_invitation.consume(verified.get("jti"), recipient))
  except Exception:
    return False


def main():
  from openpilot.system.asius import methods

  try:
    set_core_affinity([0, 1, 2, 3])
  except Exception:
    cloudlog.exception("failed to set core affinity")

  params = Params()
  dongle_id = params.get("DongleId")
  if not is_identity(dongle_id):
    raise RuntimeError('Device identity is unavailable; relay connection cannot start')

  conn_start = None
  conn_retries = 0
  while True:
    relay_host = params.get("ApiHost", return_default=True)
    if not params.get("ApiEnabled", return_default=True):
      time.sleep(1)
      continue
    ws = None
    try:
      if conn_start is None:
        conn_start = time.monotonic()

      ws_uri = relay_url(relay_host) + "/v1/room/" + dongle_id + "/" + dongle_id
      cloudlog.event("relayd.main.connecting_ws", ws_uri=ws_uri, retries=conn_retries)
      tls = ssl.create_default_context()
      ws = create_connection(ws_uri,
                             enable_multithread=True,
                             timeout=30.0,
                             sslopt={"context": tls})
      challenge = json.loads(ws.recv())
      if challenge.get("type") != "challenge" or not isinstance(challenge.get("challenge"), str):
        raise ValueError("relay did not send an authentication challenge")
      proof = f"asius-room-auth-pq-v1\n{dongle_id}\n{dongle_id}\n{challenge['challenge']}\n".encode()
      signature = b64(get_device_private_key().sign(proof))
      ws.send(json.dumps({"type": "authenticate", "signature": signature, "key": b64(get_device_private_key().public_key().public_bytes_raw())}))
      if json.loads(ws.recv()).get("type") != "ready":
        raise ValueError("relay authentication failed")
      cloudlog.event("relayd.main.connected_ws", ws_uri=ws_uri, retries=conn_retries, duration=time.monotonic() - conn_start)
      conn_start = None

      conn_retries = 0
      methods.handle_long_poll(ws, relay_host)
    except (KeyboardInterrupt, SystemExit):
      break
    except Exception:
      cloudlog.exception("relayd.main.exception")
      conn_retries += 1
      params.remove("LastAthenaPingTime")
    finally:
      if ws is not None:
        ws.close()

    time.sleep(backoff(conn_retries))


if __name__ == "__main__":
  run_daemon("relayd", main)
