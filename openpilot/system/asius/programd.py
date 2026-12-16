"""openpilot as a VamOS program: registers its app methods with the VamOS agent and sends live state and the busy lock.

The VamOS agent owns the app connection (relay and Bluetooth), pairing, and device settings. Contract: VamOS docs/agent.md.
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
RECONNECT_S = 2.


# Methods for apps with the read role (VamOS docs/agent.md, "Roles"): a car screen sees Live, recordings, and
# settings and sets the navigation. It does not change settings or software and sends nothing into the car.
READ_METHODS = frozenset({
  "getVersion", "getMessage", "getParams", "getParamCatalog", "readParamValue", "getOnboarding",
  "prepareLive", "startStream", "startLocalVideo", "renewLocalVideo", "stopLocalVideo", "startLocalStream",
  "getRouteUploadProgress", "requestRouteUpload",
  "getNavigationState", "getNavigationRoute", "getNavigationPreview", "getRecentNavDestinations", "searchNavigation",
  "retrieveNavigationLocation", "previewNavigation", "setNavDestination", "clearNavDestination",
  "claimNavigationRequest", "writeNavigationResponse", "releaseNavigationRequest",
})


def peer_methods(sender: str, role: str = "write") -> dict:
  from openpilot.system.asius.local_video import methods as local_video_methods
  from openpilot.system.asius.navigation_proxy import NavigationRequests
  return methods.dispatcher | local_video_methods(sender, role) | NavigationRequests().methods(sender) | {
    "startStream": methods.stream_method(role),
    "writeParamValue": lambda **kwargs: methods.parameter_editor.write(sender, **kwargs),
  }


def method_names() -> list[str]:
  names = set(methods.dispatcher) | set(peer_methods(""))
  return sorted(names)


def engaged(sm: messaging.SubMaster) -> bool:
  return bool(sm.alive["selfdriveState"] and sm["selfdriveState"].enabled)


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


def serve_calls(connection: AgentConnection, pool: ThreadPoolExecutor) -> None:
  def run(message: dict) -> None:
    body = {"jsonrpc": "2.0", "id": message.get("id"), "method": message.get("method"), "params": message.get("params") or {}}
    role = "write" if message.get("role") == "write" else "read"
    reply = json.loads(handle(body, peer_methods(str(message.get("sender", "")), role)))
    result = {"type": "result", "id": message.get("id")}
    result.update({"error": reply["error"]} if "error" in reply else {"result": reply.get("result")})
    try:
      connection.send(result)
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
          pool.submit(run, message)
        elif message.get("type") == "error":
          cloudlog.error(f"programd: the agent refused the connection: {message.get('error')}")
  except (OSError, ValueError):
    cloudlog.exception("programd.read_failed")
  finally:
    connection.close()


def run_connection(sock: socket.socket, sm: messaging.SubMaster, params: Params, pool: ThreadPoolExecutor) -> None:
  connection = AgentConnection(sock)
  version = get_build_metadata().openpilot.version
  connection.send({"type": "hello", "protocol": PROTOCOL, "name": "openpilot", "version": version, "methods": method_names(),
                   "readMethods": sorted(READ_METHODS)})
  # soundd owns the speaker while openpilot runs, so it speaks pairing itself.
  connection.send({"type": "subscribe", "events": ["pairing-speech"]})
  reader = threading.Thread(target=serve_calls, args=(connection, pool), daemon=True, name="programd-calls")
  reader.start()
  sampler = methods.LiveStateSampler(sm, params)
  busy = None
  while not connection.closed.is_set():
    started = time.monotonic()
    try:
      state = methods._json_safe(sampler.sample())
      connection.send({"type": "state", "state": state})
      now_busy = engaged(sm)
      if now_busy != busy:
        busy = now_busy
        connection.send({"type": "busy", "busy": busy, "reason": "engaged"})
    except OSError:
      break
    except Exception:
      cloudlog.exception("programd.state_failed")
    connection.closed.wait(max(0., STATE_INTERVAL_S - (time.monotonic() - started)))
  connection.close()


def main() -> None:
  from openpilot.system.asius import storage_home

  params = Params()
  stop = threading.Event()
  threading.Thread(target=storage_home.run, args=(stop, params), daemon=True, name="storage_home").start()
  sm = messaging.SubMaster(methods.LIVE_STATE_SERVICES)
  pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="programd-rpc")
  while True:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      sock.connect(AGENT_SOCKET)
      cloudlog.event("programd.connected", socket=AGENT_SOCKET)
      run_connection(sock, sm, params, pool)
    except OSError:
      sock.close()
    time.sleep(RECONNECT_S)


if __name__ == "__main__":
  main()
