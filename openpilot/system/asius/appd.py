"""openpilot as a VamOS program: registers its app methods with vamosd and sends live state and the busy lock.

vamosd owns the app connection (relay and Bluetooth), pairing, and device settings. Contract: VamOS docs/vamosd.md.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.common.version import get_build_metadata
from openpilot.system.asius import methods
from openpilot.system.asius.vamos import AGENT_SOCKET, PROTOCOL
from openpilot.system.athena.rpc import handle

STATE_INTERVAL_S = 0.2
OFFROAD_STATE_INTERVAL_S = 1.0
OFFROAD_STATE_HEARTBEAT_S = 10.0
RECONNECT_S = 2.
DEVICE_BUSY = -32001
RPC_BUSY = -32002
MAX_IN_FLIGHT_CALLS = 64
_in_flight_calls = threading.BoundedSemaphore(MAX_IN_FLIGHT_CALLS)


# Methods for apps with the read role (VamOS docs/vamosd.md, "Roles"): a car screen sees Live, recordings, and
# settings and sets the navigation. It does not change settings or software and sends nothing into the car.
READ_METHODS = frozenset({
  "getMessage", "getParams", "getOnboarding",
  "prepareLive", "startStream", "startLocalVideo", "renewLocalVideo", "stopLocalVideo",
  "getRouteUploadProgress", "requestRouteUpload",
  "getNavigationRoute", "getRecentNavigationDestinations", "searchNavigation",
  "retrieveNavigationLocation", "previewNavigation", "setNavigationDestination",
})

# Methods refused while openpilot is actively controlling the vehicle (`busy_reason` is not None).
# Covers parameter writes (including debug/maneuver modes and calibration reset), software updates, storage, and onboarding.
BUSY_BLOCKED_METHODS = frozenset({
  "setParams",
  "checkSoftwareUpdate",
  "downloadSoftwareUpdate",
  "setUpdateBranch",
  "installSoftwareUpdate",
  "setStorageHost",
  "setOnboarding",
})


_LOCAL_VIDEO_METHODS = frozenset({"startLocalVideo", "renewLocalVideo", "stopLocalVideo"})
_HTTP_PROXY_METHODS = frozenset({"claimHttpRequest", "sendHttpResponse"})
_proxy_requests = None


def _get_proxy_requests():
  global _proxy_requests
  if _proxy_requests is None:
    from openpilot.system.asius.http_proxy import ProxyRequests
    _proxy_requests = ProxyRequests()
  return _proxy_requests


def peer_methods(sender: str, role: str = "write") -> dict:
  from openpilot.system.asius.local_video import methods as local_video_methods
  return methods.dispatcher | local_video_methods(sender) | _get_proxy_requests().methods(sender) | {
    "startStream": methods.stream_method(sender, role),
  }


def method_names() -> list[str]:
  names = set(methods.dispatcher) | set(peer_methods(""))
  return sorted(names)


def busy_reason(sm: messaging.SubMaster) -> str | None:
  """Hold the busy lock only while openpilot or Panda controls are actively engaged (never on ignition alone)."""
  if (sm.alive["selfdriveState"] and sm["selfdriveState"].enabled) or (
    sm.alive["pandaStates"] and any(p.controlsAllowed for p in sm["pandaStates"])
  ):
    return "engaged"
  return None


def dispatch_call(message: dict, busy: str | None = None) -> dict:
  method = message.get("method")
  if busy is not None and method in BUSY_BLOCKED_METHODS:
    return {
      "type": "result",
      "id": message.get("id"),
      "error": {"code": DEVICE_BUSY, "message": f"Device is busy: {busy}", "data": {"reason": busy}},
    }
  body = {"jsonrpc": "2.0", "id": message.get("id"), "method": method, "params": message.get("params") or {}}
  if method in methods.dispatcher:
    dispatcher = methods.dispatcher
  elif method == "startStream":
    role = "write" if message.get("role") == "write" else "read"
    dispatcher = {"startStream": methods.stream_method(str(message.get("sender", "")), role)}
  elif method in _LOCAL_VIDEO_METHODS:
    from openpilot.system.asius.local_video import methods as local_video_methods
    dispatcher = local_video_methods(str(message.get("sender", "")))
  elif method in _HTTP_PROXY_METHODS:
    dispatcher = _get_proxy_requests().methods(str(message.get("sender", "")))
  else:
    dispatcher = methods.dispatcher
  reply = json.loads(handle(body, dispatcher))
  result = {"type": "result", "id": message.get("id")}
  result.update({"error": reply["error"]} if "error" in reply else {"result": reply.get("result")})
  return result


class AgentConnection:
  def __init__(self, sock: socket.socket):
    self.sock = sock
    self.lock = threading.Lock()
    self.closed = threading.Event()

  def send(self, message: dict) -> None:
    data = json.dumps(message, separators=(",", ":"), default=str).encode() + b"\n"
    with self.lock:
      self.sock.sendall(data)

  def close(self) -> None:
    self.closed.set()
    try:
      self.sock.close()
    except OSError:
      pass


def serve_calls(connection: AgentConnection, pool: ThreadPoolExecutor, get_busy=lambda: None) -> None:
  def run(message: dict) -> None:
    try:
      result = dispatch_call(message, get_busy())
      try:
        connection.send(result)
      except OSError:
        connection.close()
    finally:
      _in_flight_calls.release()

  def send_busy(message: dict) -> None:
    try:
      connection.send({
        "type": "result",
        "id": message.get("id"),
        "error": {"code": RPC_BUSY, "message": "Device is busy. Try again shortly."},
      })
    except OSError:
      connection.close()

  buffer = b""
  try:
    while not connection.closed.is_set():
      chunk = connection.sock.recv(65536)
      if not chunk:
        break
      buffer += chunk
      while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        if not line.strip():
          continue
        message = json.loads(line)
        if message.get("type") == "call":
          if not _in_flight_calls.acquire(blocking=False):
            send_busy(message)
            continue
          submitted = False
          try:
            pool.submit(run, message)
            submitted = True
          except RuntimeError:
            send_busy(message)
          finally:
            if not submitted:
              _in_flight_calls.release()
        elif message.get("type") == "error":
          cloudlog.error(f"appd: vamosd refused the connection: {message.get('error')}")
  except (OSError, ValueError):
    cloudlog.exception("appd.read_failed")
  finally:
    connection.close()


def _state_signature(state: dict) -> dict:
  sig = {k: v for k, v in state.items() if k != "sampledAt"}
  services = sig.get("services")
  if isinstance(services, dict) and isinstance(services.get("deviceState"), dict):
    sig["services"] = {
      **services,
      "deviceState": {k: v for k, v in services["deviceState"].items() if k != "uptime"},
    }
  return sig


def run_connection(sock: socket.socket, sm: messaging.SubMaster, params: Params, pool: ThreadPoolExecutor) -> None:
  connection = AgentConnection(sock)
  version = get_build_metadata().openpilot.version
  connection.send({"type": "hello", "protocol": PROTOCOL, "name": "openpilot", "version": version, "methods": method_names(),
                   "readMethods": sorted(READ_METHODS)})
  # soundd owns the speaker while openpilot runs, so it speaks pairing itself.
  connection.send({"type": "subscribe", "events": ["pairing-speech"]})
  busy_state: list[str | None] = [None]
  reader = threading.Thread(target=serve_calls, args=(connection, pool, lambda: busy_state[0]), daemon=True, name="appd-calls")
  reader.start()
  sampler = methods.LiveStateSampler(sm, params)
  sent_busy = False
  last_state_sig: dict | None = None
  last_state_sent = -float("inf")
  while not connection.closed.is_set():
    started = time.monotonic()
    active = False
    try:
      state = sampler.sample()
      active = ((sm.alive["deviceState"] and sm["deviceState"].started) or
                sm.alive["driverMonitoringState"] or sampler.is_live_streaming)
      state_sig = _state_signature(state)
      if active or state_sig != last_state_sig or started - last_state_sent >= OFFROAD_STATE_HEARTBEAT_S:
        connection.send({"type": "state", "state": state})
        last_state_sig = state_sig
        last_state_sent = started
      now_busy = busy_reason(sm)
      if not sent_busy or now_busy != busy_state[0]:
        busy_state[0] = now_busy
        sent_busy = True
        connection.send({"type": "busy", "busy": now_busy is not None, "reason": now_busy or "idle"})
    except OSError:
      break
    except Exception:
      cloudlog.exception("appd.state_failed")
    interval = STATE_INTERVAL_S if active else OFFROAD_STATE_INTERVAL_S
    connection.closed.wait(max(0., interval - (time.monotonic() - started)))
  connection.close()


def main() -> None:
  from openpilot.system.asius import storage_home

  params = Params()
  stop = threading.Event()
  threading.Thread(target=storage_home.run, args=(stop, params), daemon=True, name="storage_home").start()
  sm = messaging.SubMaster([*methods.LIVE_STATE_SERVICES, "pandaStates"])
  pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="appd-rpc")
  while True:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      sock.connect(AGENT_SOCKET)
      cloudlog.event("appd.connected", socket=AGENT_SOCKET)
      run_connection(sock, sm, params, pool)
    except OSError:
      sock.close()
    time.sleep(RECONNECT_S)


if __name__ == "__main__":
  main()
