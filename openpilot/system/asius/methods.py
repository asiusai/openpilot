"""RPC methods shared by the Asius app transports."""

from __future__ import annotations

import base64
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast
from collections.abc import Callable

import capnp
import requests
from capnp import KjException
from websocket import ABNF, WebSocket, WebSocketTimeoutException

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, opendbc_import_path
from openpilot.system.asius.clock import ClockChallenges
from openpilot.system.asius.access_policy import check_param_write, ignition_state, require_ignition_off
from openpilot.system.asius.identity import get_device_private_key
from openpilot.system.asius.relay_room import RelayRoom
from openpilot.system.asius.pairing_invitation import permits_admission
from openpilot.system.asius.device_name import device_hostname
from openpilot.common.params import Params, ParamKeyType
from openpilot.common.hardware import HARDWARE
from openpilot.common.swaglog import cloudlog
from openpilot.common.version import get_build_metadata, terms_version, training_version
from openpilot.system.athena.rpc import Dispatcher, boolean, dict_of, either, handle, integer, list_of, number, one_of, regex
from openpilot.system.webrtc.in_car import gpu_status, offroad_alerts
from openpilot.system.asius.terminal import TerminalManager
from openpilot.system.asius.param_editor import ParameterEditor
from openpilot.system.asius.relayd import (
  authorize_app,
  load_authorized_apps,
  pairing_url,
  forget_app,
  verify_pair_token,
)
from openpilot.system.asius.onboarding import Onboarding
from openpilot.system.asius.navigation import (getNavigationPreview, getNavigationRoute, getNavigationState, getRecentNavDestinations,
                                               previewNavigation, retrieveNavigationLocation, searchNavigation, setNavDestination)
from openpilot.system.asius.navigation_proxy import NavigationRequests, BLOCKING_METHODS

# Load car.capnp directly without importing opendbc.car (which pulls in numpy).
_car_capnp = capnp.load(os.path.join(opendbc_import_path, "car.capnp"), imports=[opendbc_import_path])
RECONNECT_TIMEOUT_S = 70
WS_FRAME_SIZE = 4096
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip() if Path("/proc/sys/kernel/random/boot_id").is_file() else ""
try:
  _OS_VERSION = HARDWARE.get_os_version() or ""
except OSError:
  _OS_VERSION = ""


LIVE_STATE_INTERVAL_S = 0.2
VAMOS_UPDATE_STATE_FILE = Path("/data/vamos-update/state.json")
VAMOS_WIFI_COMMAND = Path("/usr/bin/vamos-wifi")
FORK = "openpilot"  # Stable software identity for app controls.
SAVE_PARAMS_BLOCKED_KEYS = {
  "AccessToken",
  "ApiEnabled",
  "ApiHost",
  "AppAuthorizedKeys",
  "AppTerminalEnabled",
  "HasAcceptedTerms",
  "CompletedTrainingVersion",
  "BluetoothPairingUntil",
  "AthenadUploadQueue",
  "DeviceName",
  "DongleId",
  "StorageHost",
  "StorageUploadEnabled",
  "StorageUploadState",
  "GithubSshKeys",
  "GithubUsername",
  "HardwareSerial",
  "IsOffroad",
  "LastAthenaPingTime",
  "SecOCKey",
  "AthenadPid",
  "BluetoothdPid",
  "RelayPid",
}
LIVE_STATE_SERVICES = [
  "deviceState",
  "carState",
  "gpsLocation",
  "gpsLocationExternal",
  "navInstruction",
  "peripheralState",
  "extrinsicsCalibration",
  "managerState",
  "onroadEvents",
  "selfdriveState",
  "driverMonitoringState",
  "modelV2",
]
parameter_editor = ParameterEditor(SAVE_PARAMS_BLOCKED_KEYS)
LIVE_STATE_PARAM_KEYS = [
  "NavigationEnabled",
  "ShareDrivingData",
  "OpenpilotEnabledToggle",
  "DisengageOnAccelerator",
  "AlwaysOnDM",
  "InitialCruiseSpeedKph",
  "LongitudinalPersonality",
  "IsLdwEnabled",
  "VoiceAlertsEnabled",
  "RecordFront",
  "RecordAudio",
  "IsMetric",
  "SshEnabled",
  "PhysicalPasswordLogin",
  "AppTerminalEnabled",
  "AdbEnabled",
  "JoystickDebugMode",
  "LongitudinalManeuverMode",
  "LateralManeuverMode",
  "AlphaLongitudinalEnabled",
  "ShowDebugInfo",
  "GsmMetered",
  "GsmRoaming",
  "GsmApn",
]


dispatcher = Dispatcher()
onboarding = Onboarding()
NETWORK_ONLY_METHODS = {"startStream"}
LIVE_STATE_FIELDS = {
  "deviceState": ("started", "deviceType", "thermalStatus", "fanSpeedRpm", "networkType", "networkStrength", "cpuTempC", "gpuTempC", "memoryTempC",
                  "freeSpacePercent",
                  "memoryUsagePercent", "somPowerDrawW", "powerDrawW", "chestnutPresent", "usbState", "uptime"),
  "carState": ("vEgo", "vEgoCluster", "vCruiseCluster", "gearShifter", "canValid"),
  "peripheralState": ("pandaType", "voltage", "current"),
  "extrinsicsCalibration": ("calStatus", "calPerc", "rpyCalib", "height"),
  "gpsLocation": ("connected", "hasFix", "latitude", "longitude", "horizontalAccuracy", "source", "unixTimestampMillis",
                  "speed", "bearingDeg", "bearingAccuracyDeg", "sampleMonoTime"),
  "gpsLocationExternal": ("connected", "hasFix", "latitude", "longitude", "horizontalAccuracy", "source", "unixTimestampMillis",
                          "speed", "bearingDeg", "bearingAccuracyDeg", "sampleMonoTime"),
  "navInstruction": ("maneuverPrimaryText", "maneuverSecondaryText", "maneuverType", "maneuverModifier",
                     "maneuverDistance", "distanceRemaining", "timeRemaining"),
  "selfdriveState": ("enabled", "active", "engageable", "alertText1", "alertText2", "alertStatus", "alertSize", "alertType"),
}
def _string(value: Any) -> bool:
  return isinstance(value, str)


def _json_value(value: Any) -> bool:
  if value is None or isinstance(value, (str, bool, int)):
    return True
  if isinstance(value, float):
    return math.isfinite(value)
  if isinstance(value, list):
    return all(_json_value(item) for item in value)
  return isinstance(value, dict) and all(isinstance(key, str) and _json_value(item) for key, item in value.items())


def getMessage(service: str, timeout: int = 1000) -> dict:
  sock = messaging.sub_sock(service, timeout=timeout)
  try:
    ret = messaging.recv_one(sock)
    if ret is None:
      raise TimeoutError
    return cast(dict, ret.to_dict())
  finally:
    del sock


def clearNavDestination() -> dict[str, int]:
  Params().remove("NavDestination")
  return {"success": 1}


def ws_manage(ws: WebSocket, end_event: threading.Event) -> None:
  params = Params()
  onroad_prev = None
  sock = ws.sock
  while True:
    onroad = not params.get_bool("IsOffroad")
    if onroad != onroad_prev:
      onroad_prev = onroad
      if sock is not None:
        if sys.platform == 'linux':
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, 16000 if onroad else 0)
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 7 if onroad else 30)
        elif sys.platform == 'darwin':
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 7 if onroad else 30)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 7 if onroad else 10)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 2 if onroad else 3)
    if end_event.wait(5):
      break


dispatcher.add_method(lambda s: s, method_name="echo", s=_json_value)
dispatcher.add_method(getMessage, service=one_of(*messaging.SERVICE_LIST), timeout=integer(0, 10_000))
dispatcher.add_method(setNavDestination, latitude=number(-90, 90), longitude=number(-180, 180), name=_string, address=_string,
                      previewRevision=either(one_of(None), _string), routeIndex=either(one_of(None), integer(0, 2**31 - 1)))
dispatcher.add_method(getNavigationRoute, revision=_string, offset=integer(0, 2**31 - 1))
dispatcher.add_method(previewNavigation, latitude=number(-90, 90), longitude=number(-180, 180), name=_string, address=_string)
dispatcher.add_method(getNavigationPreview, revision=_string, offset=integer(0, 2**31 - 1))
dispatcher.add_method(searchNavigation, query=_string, session=_string, latitude=either(one_of(None), number(-90, 90)),
                      longitude=either(one_of(None), number(-180, 180)), language=_string)
dispatcher.add_method(retrieveNavigationLocation, mapboxId=_string, session=_string)
for method in (
  getRecentNavDestinations,
  getNavigationState,
  clearNavDestination,
):
  dispatcher.add_method(method)

relay_room = None


def handle_long_poll(ws: WebSocket, relay_host: str) -> None:
  from openpilot.system.asius import storage_home
  global relay_room
  params = Params()
  owner = params.get("DongleId")
  relay_room = RelayRoom(get_device_private_key(), load_authorized_apps,
                         lambda admission: permits_admission(admission, owner), handle_peer_message,
                         on_remove=terminal_manager.close_peer)
  end_event = threading.Event()

  threads = [
    threading.Thread(target=storage_home.run, args=(end_event, params), name='storage_home'),
    threading.Thread(target=ws_manage, args=(ws, end_event), name='ws_manage'),
    threading.Thread(target=ws_recv, args=(ws, end_event), name='ws_recv'),
    threading.Thread(target=ws_send, args=(ws, end_event), name='ws_send'),
    threading.Thread(target=live_state_handler, args=(end_event,), name='live_state_handler'),
  ]

  for thread in threads:
    thread.start()
  try:
    while not end_event.wait(0.25):
      if not params.get("ApiEnabled", return_default=True) or params.get("ApiHost", return_default=True) != relay_host:
        end_event.set()
  except (KeyboardInterrupt, SystemExit):
    end_event.set()
    raise
  finally:
    end_event.set()
    relay_room.wakeup.set()
    for thread in threads:
      cloudlog.debug(f"relayd.joining {thread.name}")
      thread.join()
    relay_room.clear()
    terminal_manager.close_all()


@dispatcher.add_method
def getVersion() -> dict[str, str]:
  build_metadata = get_build_metadata()
  return {
    "version": build_metadata.openpilot.version,
    "remote": build_metadata.openpilot.git_normalized_origin,
    "branch": build_metadata.channel,
    "commit": build_metadata.openpilot.git_commit,
    "commit_date": build_metadata.openpilot.git_commit_date.strip("'").split()[0],
    "fork": FORK,
    "termsVersion": terms_version,
    "trainingVersion": training_version,
  }


# These values already have dedicated read access. Their writes stay restricted.
READ_PARAMS_BLOCKED_KEYS = SAVE_PARAMS_BLOCKED_KEYS - {
  "ApiEnabled", "ApiHost", "DeviceName", "HasAcceptedTerms", "CompletedTrainingVersion",
  "GithubUsername", "GithubSshKeys", "StorageHost", "StorageUploadEnabled",
}


def _read_params(params: Params, names: list[str]) -> dict[str, Any]:
  import datetime

  result: dict[str, Any] = {}
  for name in dict.fromkeys(names):
    params.check_key(name)
    if name in READ_PARAMS_BLOCKED_KEYS or params.get_type(name) == ParamKeyType.BYTES:
      continue
    value = params.get(name)
    result[name] = value.timestamp() if isinstance(value, datetime.datetime) else value
  return result


@dispatcher.add_method(names=list_of(_string))
def getParams(names: list[str]) -> dict[str, Any]:
  if len(names) > 256:
    raise ValueError("Expected a list of up to 256 parameter names")
  return _read_params(Params(), names)


@dispatcher.add_method(after=_string, limit=integer(1, 40))
def getParamCatalog(after: str = '', limit: int = 24) -> dict:
  return parameter_editor.catalog(after, limit)


@dispatcher.add_method(name=_string, revision=_string, offset=integer(0, 2**31 - 1))
def readParamValue(name: str, revision: str, offset: int = 0) -> dict:
  return parameter_editor.read(name, revision, offset)


@dispatcher.add_method(params_to_update=dict_of(_string, _json_value))
def saveParams(params_to_update: dict[str, str | bool | int | float | dict | list | None]) -> dict[str, str]:
  params = Params()
  results = {}

  for key, value in params_to_update.items():
    try:
      if key in SAVE_PARAMS_BLOCKED_KEYS:
        results[key] = "error: blocked"
        continue
      check_param_write(key)
      if value is None:
        params.remove(key)
        results[key] = "ok: removed"
      else:
        params.put(key, value, block=True)
        results[key] = "ok"
    except Exception as e:
      results[key] = f"error: {e}"

  return results


def getDeviceName() -> str:
  return Params().get("DeviceName") or {
    "tici": "comma 3", "tizi": "comma 3X", "mici": "comma four",
  }.get(HARDWARE.get_device_type(), "Asius v0")


@dispatcher.add_method(name=_string)
def setDeviceName(name: str) -> dict[str, str]:
  name = name.strip()
  if not name or len(name) > 40 or not name.isprintable():
    raise ValueError("device name must be 1-40 printable characters")
  Params().put("DeviceName", name, block=True)
  return {"name": name}


@dispatcher.add_method
def getAuthorizedPeers() -> dict[str, Any]:
  return {
    "peers": [
      {
        "publicKey": public_key,
        "label": app.get("label"),
        "createdAt": app.get("createdAt"),
      }
      for public_key, app in load_authorized_apps().items()
    ],
  }


@dispatcher.add_method(publicKey=_string)
def removeAuthorizedPeer(publicKey: str) -> dict[str, Any]:
  return {"removed": forget_app(publicKey)}


@dispatcher.add_method
def getPairingUrl() -> str:
  require_ignition_off()
  params = Params()
  dongle_id = params.get("DongleId") or ""
  return pairing_url(dongle_id)


@dispatcher.add_method(username=regex(r'\s*(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?)?\s*'))
def setGithubUsername(username: str) -> dict[str, str]:
  require_ignition_off()
  params = Params()
  username = username.strip()
  if not username:
    params.remove("GithubUsername")
    params.remove("GithubSshKeys")
    return {"GithubUsername": "ok: removed", "GithubSshKeys": "ok: removed"}

  response = requests.get(f"https://github.com/{username}.keys", timeout=15)
  response.raise_for_status()
  keys = response.text.strip()
  if not keys:
    raise Exception(f"No SSH keys found for user '{username}'")

  require_ignition_off()
  params.put("GithubUsername", username, block=True)
  params.put("GithubSshKeys", keys, block=True)
  return {"GithubUsername": "ok", "GithubSshKeys": "ok"}


TAILSCALE_COMMAND = ["sudo", "-n", "tailscale"]
TAILSCALE_SOCKET = Path("/var/run/tailscale/tailscaled.sock")
TAILSCALE_ENABLED = Path("/data/tailscale/enabled")
TAILSCALE_SERVICE = Path("/var/service/tailscaled")  # VamOS runit service; AGNOS has none


@dispatcher.add_method
def getTailscaleState() -> dict[str, Any]:
  if not TAILSCALE_SOCKET.exists():
    return {"running": False, "connected": False, "user": None}
  try:
    raw = subprocess.check_output([*TAILSCALE_COMMAND, "status", "--json"], stderr=subprocess.STDOUT, encoding="utf-8", timeout=5)
    status = json.loads(raw)
  except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
    return {"running": False, "connected": False, "user": None, "error": str(e)}

  connected = status.get("BackendState") == "Running"
  self_state = status.get("Self", {})
  user_id = str(self_state.get("UserID", ""))
  user = status.get("User", {}).get(user_id, {}).get("LoginName") or status.get("CurrentTailnet", {}).get("Name") if connected else None

  return {
    "running": True,
    "connected": connected,
    "user": user,
    "authUrl": status.get("AuthURL") or None,
    "ips": status.get("TailscaleIPs", []),
    "hostname": self_state.get("HostName") or None,
    "dnsName": self_state.get("DNSName") or None,
  }


@dispatcher.add_method(disconnect=boolean)
def configureTailscale(disconnect: bool = False) -> str | None:
  if not TAILSCALE_SERVICE.is_dir():
    raise RuntimeError("Tailscale is not available on this device.")
  if disconnect:
    subprocess.run([*TAILSCALE_COMMAND, "logout"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    subprocess.run(["sudo", "-n", "rm", "-f", str(TAILSCALE_ENABLED)], check=True)
    subprocess.run(["sudo", "-n", "sv", "down", "tailscaled"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["sudo", "-n", "sv", "down", "tailscaled/log"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return None

  subprocess.run(["sudo", "-n", "install", "-d", "-m", "700", str(TAILSCALE_ENABLED.parent)], check=True)
  subprocess.run(["sudo", "-n", "touch", str(TAILSCALE_ENABLED)], check=True)
  subprocess.run(["sudo", "-n", "rm", "-f", "/var/service/tailscaled/down"], check=True)
  subprocess.run(["sudo", "-n", "rm", "-f", "/var/service/tailscaled/log/down"], check=True)
  subprocess.run(["sudo", "-n", "sv", "up", "tailscaled/log"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  subprocess.run(["sudo", "-n", "sv", "up", "tailscaled"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
  for _ in range(50):
    if TAILSCALE_SOCKET.exists():
      break
    time.sleep(0.1)

  state = getTailscaleState()
  if state["connected"]:
    return None
  if state.get("authUrl"):
    return cast(str, state["authUrl"])

  subprocess.run(
    [*TAILSCALE_COMMAND, "login", f"--hostname={device_hostname(getDeviceName())}", "--accept-dns=false", "--ssh=false", "--timeout=1s"],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    timeout=3,
  )
  state = getTailscaleState()
  if state.get("authUrl"):
    return cast(str, state["authUrl"])
  raise RuntimeError("Tailscale did not provide a login URL")


def _local_ips() -> list[dict[str, str]]:
  try:
    output = subprocess.check_output(["ip", "-j", "addr", "show"], encoding="utf-8")
    interfaces = json.loads(output)
    return [
      {"interface": iface.get("ifname", ""), "address": addr.get("local", "")}
      for iface in interfaces
      for addr in iface.get("addr_info", [])
      if addr.get("family") == "inet" and addr.get("local")
    ]
  except Exception:
    cloudlog.exception("relayd.local_ips.exception")
    return []


def _nmcli(args: list[str], sensitive: bool = False, input_text: str | None = None) -> str:
  try:
    return subprocess.check_output(
      ["sudo", "-n", "nmcli", *args],
      input=input_text,
      stderr=subprocess.STDOUT,
      encoding="utf-8",
    )
  except subprocess.CalledProcessError as e:
    safe_args = args.copy()
    secrets = []
    if sensitive:
      for index in range(1, len(safe_args)):
        if safe_args[index - 1] in ("password", "802-11-wireless-security.psk"):
          secrets.append(safe_args[index])
          safe_args[index] = "<redacted>"
    output = e.output if not sensitive or secrets else ""
    for secret in secrets:
      output = output.replace(secret, "<redacted>")
    raise Exception(f"nmcli failed: {' '.join(safe_args)} {output}".strip()) from e


def _nmcli_fields(line: str) -> list[str]:
  fields = []
  current = []
  escaped = False
  for char in line.rstrip("\n"):
    if escaped:
      current.append(char)
      escaped = False
    elif char == "\\":
      escaped = True
    elif char == ":":
      fields.append("".join(current))
      current = []
    else:
      current.append(char)
  if escaped:
    current.append("\\")
  fields.append("".join(current))
  return fields


def _tethering_ssid() -> str:
  dongle_id = Params().get("DongleId")
  return "weedle" + (f"-{dongle_id[:4]}" if dongle_id else "")


def _wifi_profiles(saved_only: bool = False) -> list[tuple[str, str]]:
  """Return (SSID, profile UUID) pairs, most recently connected first."""
  timestamps: dict[str, int] = {}
  for line in _nmcli(["-t", "-f", "UUID,TYPE,TIMESTAMP", "connection", "show"]).splitlines():
    fields = _nmcli_fields(line)
    if len(fields) == 3 and fields[1] == "802-11-wireless":
      timestamp = int(fields[2] or 0)
      # NetworkManager can keep a profile after an unsuccessful first join.
      if timestamp or not saved_only:
        timestamps[fields[0]] = timestamp
  if not timestamps:
    return []

  # A profile can be renamed, and several profiles can refer to the same SSID.
  args = [arg for uuid in timestamps for arg in ("uuid", uuid)]
  details = _nmcli(["-t", "-m", "multiline", "--escape", "yes", "-f", "connection.uuid,802-11-wireless.ssid", "connection", "show", *args])
  profiles = []
  uuid = ""
  for line in details.splitlines():
    match _nmcli_fields(line):
      case ["connection.uuid", value]:
        uuid = value
      case ["802-11-wireless.ssid", ssid] if uuid in timestamps and ssid:
        profiles.append((ssid, uuid))
  return sorted(profiles, key=lambda profile: timestamps[profile[1]], reverse=True)


def _delete_wifi_connections(ssid: str) -> None:
  for profile_ssid, uuid in _wifi_profiles():
    if profile_ssid == ssid:
      _nmcli(["connection", "delete", "uuid", uuid])


def _vamos_wifi(args: list[str], password: str = "") -> bool:
  if not VAMOS_WIFI_COMMAND.is_file():
    return False
  try:
    subprocess.check_output(
      ["sudo", "-n", str(VAMOS_WIFI_COMMAND), *args],
      input=f"{password}\n",
      stderr=subprocess.STDOUT,
      encoding="utf-8",
    )
  except subprocess.CalledProcessError as e:
    raise Exception(e.output.strip() or f"vamos-wifi {' '.join(args)} failed") from e
  return True


def _validate_ssid(ssid: str) -> None:
  if not ssid or len(ssid.encode("utf-8")) > 32 or ssid.startswith("-") or any(c in "\n\r\0" for c in ssid):
    raise ValueError("Invalid Wi-Fi network name")


def _validate_wifi_password(password: str) -> None:
  if any(c in "\n\r\0" for c in password):
    raise ValueError("Wi-Fi passwords cannot contain line breaks")


def _activate_new_wifi_connection(ssid: str, password: str, hidden: bool) -> None:
  _validate_ssid(ssid)
  _validate_wifi_password(password)
  if _vamos_wifi(["connect", ssid, *(["--hidden"] if hidden else [])], password):
    return

  name = f"openpilot connection {ssid}"
  _delete_wifi_connections(ssid)

  try:
    # Give NetworkManager only the user intent. It completes the connection
    # from the selected AP's capabilities, including its security mode.
    args = [*(["--ask"] if password else []), "--wait", "45"]
    args += ["device", "wifi", "connect", ssid, "ifname", "wlan0", "name", name]
    if hidden:
      args += ["hidden", "yes"]
    _nmcli(args, sensitive=bool(password), input_text=f"{password}\n" if password else None)
  except Exception as e:
    _delete_wifi_connections(ssid)
    raise Exception(f"Could not connect to {ssid}. Check the password and hotspot settings.") from e


_network_operation_lock = threading.Lock()
_network_operation: dict[str, str | float] = {"action": "", "ssid": "", "state": "idle", "error": "", "updatedAt": 0.0}


def _network_operation_snapshot() -> dict[str, str | float]:
  with _network_operation_lock:
    return _network_operation.copy()


def _start_network_operation(action: str, ssid: str, callback: Callable[[], None]) -> dict[str, int | str]:
  global _network_operation
  with _network_operation_lock:
    if _network_operation["state"] == "running":
      return {"success": 0, "error": f"network {_network_operation['action']} already in progress"}
    _network_operation = {"action": action, "ssid": ssid, "state": "running", "error": "", "updatedAt": time.time()}  # noqa: TID251

  def worker() -> None:
    global _network_operation
    # Allow the RPC response to leave over the current Wi-Fi connection before
    # NetworkManager tears it down. Bluetooth callers benefit from the same
    # asynchronous, observable operation state.
    time.sleep(0.5)
    try:
      callback()
      state, error = "succeeded", ""
    except Exception as e:
      cloudlog.exception("app.network_operation_failed action=%s ssid=%s", action, ssid)
      state, error = "failed", str(e)
    with _network_operation_lock:
      _network_operation = {"action": action, "ssid": ssid, "state": state, "error": error, "updatedAt": time.time()}  # noqa: TID251

  threading.Thread(target=worker, daemon=True, name=f"network-{action}").start()
  return {"success": 1}


def _active_wifi_connection() -> str:
  output = _nmcli(["-t", "--escape", "yes", "-f", "NAME,TYPE,DEVICE", "connection", "show", "--active"])
  for line in output.splitlines():
    fields = _nmcli_fields(line)
    if len(fields) >= 3 and fields[1] == "802-11-wireless" and fields[2] == "wlan0":
      return fields[0]
  return ""


def _active_ethernet_interface() -> str:
  output = _nmcli(["-t", "--escape", "yes", "-f", "DEVICE,TYPE,STATE", "device", "status"])
  for line in output.splitlines():
    fields = _nmcli_fields(line)
    if len(fields) >= 3 and fields[1] == "ethernet" and fields[2].startswith("connected"):
      return fields[0]
  return ""


def _nmcli_wifi_networks() -> list[dict[str, str | int | bool]]:
  saved = {ssid for ssid, _ in _wifi_profiles(saved_only=True)}
  operation = _network_operation_snapshot()
  networks_by_ssid: dict[str, dict[str, str | int | bool]] = {}
  output = _nmcli(["-t", "--escape", "yes", "-f", "ACTIVE,SSID,SIGNAL,SECURITY", "device", "wifi", "list", "ifname", "wlan0"])
  for line in output.splitlines():
    fields = _nmcli_fields(line)
    if len(fields) < 4:
      continue
    active, ssid, signal, security = fields[0], fields[1], fields[2], ":".join(fields[3:])
    if not ssid:
      continue

    network = {
      "ssid": ssid,
      "strength": int(signal or 0),
      "securityType": 0 if not security else 1,
      "saved": ssid in saved,
      "tethering": ssid == _tethering_ssid(),
      "connected": active == "yes",
      "connecting": operation["state"] == "running" and operation["action"] == "connect" and operation["ssid"] == ssid,
      "passwordRequired": bool(security) and ssid not in saved,
    }
    existing = networks_by_ssid.get(ssid)
    if existing is None or (network["connected"], network["strength"]) > (bool(existing["connected"]), int(existing["strength"])):
      networks_by_ssid[ssid] = network
  return sorted(networks_by_ssid.values(), key=lambda n: (not bool(n["connected"]), not bool(n["saved"]), -int(n["strength"]), str(n["ssid"]).lower()))


def _nmcli_wifi_state(networks: list[dict[str, str | int | bool]]) -> dict[str, str | int | None]:
  output = _nmcli(["-t", "--escape", "yes", "-f", "DEVICE,TYPE,STATE,CONNECTION", "device", "status"])
  for line in output.splitlines():
    fields = _nmcli_fields(line)
    # VamOS can expose a separate AP while wlan0 remains the upstream station.
    if len(fields) >= 4 and fields[0] == "wlan0" and fields[1] == "wifi":
      status = 2 if fields[2].startswith("connected") else 1 if fields[2] == "connecting" else 0
      connection = (fields[3].removeprefix("openpilot connection ") or None) if status else None
      if isinstance(connection, str) and connection.lower() in ("--", "none"):
        connection = None
      if status == 2:
        connection = next((str(network["ssid"]) for network in networks if network["connected"]), connection)
      return {"ssid": connection, "status": status}
  return {"ssid": None, "status": 0}


def _connection_metered() -> int:
  connection = _active_wifi_connection()
  if not connection:
    return 0
  value = _nmcli(["-t", "--escape", "yes", "-g", "connection.metered", "connection", "show", connection]).strip().lower()
  return {"yes": 1, "no": 2}.get(value, 0)


def _tethering_password() -> str:
  try:
    return _nmcli(["-s", "-g", "802-11-wireless-security.psk", "connection", "show", "Hotspot"], sensitive=True).strip()
  except Exception:
    return "swagswagcomma"


def _read_vamos_update_state() -> dict[str, Any] | None:
  try:
    value = json.loads(VAMOS_UPDATE_STATE_FILE.read_text(encoding="utf-8"))
    return _json_safe(value) if isinstance(value, dict) else None
  except (FileNotFoundError, json.JSONDecodeError, OSError):
    return None


def _software_update_state(params: Params) -> dict[str, Any]:
  # Status notifications share the link with RPC replies. Release notes and the
  # branch list are large, so they are not part of the live state.
  keys = [
    "UpdaterCurrentDescription",
    "UpdaterNewDescription",
    "UpdaterState",
    "UpdaterProgress",
    "UpdaterTargetBranch",
    "UpdaterLastFetchTime",
    "LastUpdateTime",
    "LastUpdateException",
    "UpdateAvailable",
    "UpdaterFetchAvailable",
    "UpdateFailedCount",
  ]
  state: dict[str, Any] = {}
  for key in keys:
    state[key] = _json_safe(params.get(key))
  if isinstance(state["LastUpdateException"], str):
    state["LastUpdateException"] = state["LastUpdateException"][-4096:]
  vamos_state = _read_vamos_update_state()
  if vamos_state is not None:
    state["VamosUpdate"] = vamos_state
  return state


def _signal_updated(signal_name: str) -> dict[str, int | str]:
  result = subprocess.run(["pkill", f"-{signal_name}", "-f", "openpilot.system.updated.updated"], check=False)
  if result.returncode != 0:
    raise RuntimeError("Updater is unavailable. Turn ignition off and retry.")
  return {"success": 1}


def _network_capabilities() -> dict[str, bool]:
  from openpilot.system.asius.local_video import HELPER
  supported = HARDWARE.get_device_type() in ("tici", "tizi", "mici")
  return {"hotspot": supported, "cellular": supported, "localVideo": HELPER.is_file()}


@dispatcher.add_method
def getNetworkState() -> dict:
  params = Params()
  capabilities = _network_capabilities()
  local_ips = [ip for ip in _local_ips() if ip["interface"] != "lo"]
  wifi_ip = next((ip["address"] for ip in local_ips if ip["interface"] == "wlan0"), "")
  networks = _nmcli_wifi_networks()
  wifi_state = _nmcli_wifi_state(networks)
  ethernet_interface = _active_ethernet_interface()
  network_type = int(HARDWARE.get_network_type())
  if wifi_state["status"] != 2 and ethernet_interface:
    network_type = 6
  local_ip = wifi_ip or next((ip["address"] for ip in local_ips if ip["interface"] == ethernet_interface), "")
  return {
    "capabilities": capabilities,
    "networkType": network_type,
    "networkMetered": HARDWARE.get_network_metered(HARDWARE.get_network_type()),
    "wifi": wifi_state,
    "networks": networks,
    "operation": _network_operation_snapshot(),
    "localIp": local_ip,
    "localIps": local_ips,
    "currentNetworkMetered": _connection_metered(),
    "tetheringActive": capabilities["hotspot"] and (wifi_state["ssid"] == "Hotspot" or wifi_state["ssid"] == _tethering_ssid()),
    "tetheringSsid": _tethering_ssid() if capabilities["hotspot"] else "",
    "tetheringPassword": _tethering_password() if capabilities["hotspot"] else "",
    "gsmRoaming": params.get_bool("GsmRoaming"),
    "gsmMetered": params.get_bool("GsmMetered"),
    "gsmApn": params.get("GsmApn") or "",
  }


@dispatcher.add_method
def refreshNetworks() -> dict:
  if not _vamos_wifi(["scan"]):
    _nmcli(["device", "wifi", "rescan", "ifname", "wlan0"])
  return getNetworkState()


@dispatcher.add_method(ssid=_string, password=_string, hidden=boolean)
def connectNetwork(ssid: str, password: str = "", hidden: bool = False) -> dict[str, int | str]:
  try:
    _validate_ssid(ssid)
    _validate_wifi_password(password)
  except ValueError as e:
    return {"success": 0, "error": str(e)}

  def connect() -> None:
    if not password:
      for profile_ssid, uuid in _wifi_profiles(saved_only=True):
        if profile_ssid == ssid:
          _nmcli(["--wait", "45", "connection", "up", "uuid", uuid, "ifname", "wlan0"])
          return

    _activate_new_wifi_connection(ssid, password, hidden)

  return _start_network_operation("connect", ssid, connect)


@dispatcher.add_method(ssid=_string)
def disconnectNetwork(ssid: str = "") -> dict[str, int | str]:
  active_ssid = str(_nmcli_wifi_state(_nmcli_wifi_networks())["ssid"] or "")
  if ssid and active_ssid != ssid:
    return {"success": 0, "error": f"{ssid} is not connected"}
  if not active_ssid:
    return {"success": 1}

  def disconnect() -> None:
    if not _vamos_wifi(["disconnect"]):
      _nmcli(["device", "disconnect", "wlan0"])

  return _start_network_operation("disconnect", active_ssid, disconnect)


@dispatcher.add_method(ssid=_string)
def forgetNetwork(ssid: str) -> dict[str, int | str]:
  try:
    _validate_ssid(ssid)
  except ValueError as e:
    return {"success": 0, "error": str(e)}

  def forget() -> None:
    if not _vamos_wifi(["forget", ssid]):
      _delete_wifi_connections(ssid)

  return _start_network_operation("forget", ssid, forget)


@dispatcher.add_method(enabled=boolean)
def setTethering(enabled: bool) -> dict[str, int | str]:
  if not _network_capabilities()["hotspot"]:
    return {"success": 0, "error": "Hotspot is not supported on this device"}
  if enabled:
    _nmcli(["device", "wifi", "hotspot", "ifname", "wlan0", "ssid", _tethering_ssid(), "password", _tethering_password()], sensitive=True)
  else:
    subprocess.run(["sudo", "-n", "nmcli", "connection", "down", "Hotspot"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  return {"success": 1}


@dispatcher.add_method(password=_string)
def setTetheringPassword(password: str) -> dict[str, int | str]:
  if not _network_capabilities()["hotspot"]:
    return {"success": 0, "error": "Hotspot is not supported on this device"}
  if len(password) < 8 or any(c in "\n\r\0" for c in password):
    return {"success": 0, "error": "password must be at least 8 characters"}
  _nmcli(["connection", "modify", "Hotspot", "802-11-wireless-security.psk", password], sensitive=True)
  return {"success": 1}


@dispatcher.add_method(metered=one_of("default", "metered", "unmetered", 0, 1, 2))
def setCurrentNetworkMetered(metered: int | str) -> dict[str, int]:
  connection = _active_wifi_connection()
  if not connection:
    return {"success": 0}
  value = {"default": "unknown", "metered": "yes", "unmetered": "no", 0: "unknown", 1: "yes", 2: "no"}.get(metered, "unknown")
  _nmcli(["connection", "modify", connection, "connection.metered", value])
  return {"success": 1}


@dispatcher.add_method
def checkSoftwareUpdate() -> dict[str, int | str]:
  require_ignition_off()
  return _signal_updated("SIGUSR1")


@dispatcher.add_method
def downloadSoftwareUpdate() -> dict[str, int | str]:
  require_ignition_off()
  return _signal_updated("SIGHUP")


@dispatcher.add_method(branch=_string)
def setUpdateBranch(branch: str) -> dict[str, int | str]:
  require_ignition_off()
  branch = branch.strip()
  if not branch:
    return {"success": 0, "error": "branch is required"}
  Params().put("UpdaterTargetBranch", branch, block=True)
  return checkSoftwareUpdate()


def factory_reset(sender: str) -> dict[str, int]:
  import fcntl
  import os
  from tempfile import TemporaryDirectory

  require_ignition_off()
  restore = Path("/run/vamos/lower/usr/lib/vamos/reset_checkout.py")
  if not restore.is_file() or not Path("/data").is_mount():
    raise RuntimeError("Update VamOS before requesting a factory reset")
  if Path("/run/vamos-trial-boot").exists():
    raise RuntimeError("Wait for the VamOS update to finish before resetting")
  # Serialize requests from both transports. A reboot after the rename must
  # finish the erase even if power is lost before the manager gets DoReboot.
  with open("/data/.factory-reset.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = Path("/data/__system_reset__")
    if marker.is_file():
      raise RuntimeError("Another reset is already pending")
    if not marker.exists():
      with TemporaryDirectory(dir="/data/tmp", prefix="factory-reset.") as stage:
        result = subprocess.run(["python3", "-I", str(restore), "/data/openpilot", f"{stage}/openpilot"])
        if result.returncode:
          raise RuntimeError("Could not prepare factory software. Check free space and the installed checkout.")
        os.sync()
        require_ignition_off()
        if sender not in load_authorized_apps():
          raise PermissionError("App access was removed")
        Path(stage).rename(marker)
        os.sync()
    Params().put_bool("DoReboot", True, block=True)
  return {"success": 1}


@dispatcher.add_method
def installSoftwareUpdate() -> dict[str, int]:
  require_ignition_off()
  from openpilot.system.updated.install import request_install
  request_install()
  return {"success": 1}


@dispatcher.add_method(phoneOnline=boolean)
def prepareLive(phoneOnline: bool = True) -> dict:
  from openpilot.system.asius.turn import prepare_live
  return prepare_live(phoneOnline)


STREAM_VALIDATORS = {"sdp": regex(r'[\x20-\x7e\r\n]*'), "cameras": list_of(one_of("road", "wideRoad", "driver")),
                     "bridge_services_out": list_of(one_of(*messaging.SERVICE_LIST)), "enabled": boolean, "inCar": boolean,
                     "privateLive": one_of("h264", "jpeg")}


@dispatcher.add_method(**STREAM_VALIDATORS)
def startStream(sdp: str, cameras: list[str], bridge_services_out: list[str], enabled: bool = True,
                inCar: bool = False, privateLive: str | None = None) -> dict:
  return start_stream(sdp, cameras, bridge_services_out, enabled, inCar, privateLive)


def start_stream(sdp: str, cameras: list[str], bridge_services_out: list[str], enabled: bool = True,
                 inCar: bool = False, privateLive: str | None = None, local_address: str | None = None) -> dict:
  from openpilot.system.webrtc.helpers import StreamRequestBody, post_stream_request, wait_for_webrtcd
  if len(set(cameras)) != len(cameras):
    raise ValueError("cameras must contain unique road, wideRoad or driver names")
  if any(service.endswith("EncodeData") or service == "thumbnail" for service in bridge_services_out):
    raise ValueError("Camera data requires a private Live stream")
  if (cameras or inCar or privateLive) and not (privateLive in ("h264", "jpeg") and len(cameras) == 1 and not bridge_services_out):
    raise ValueError("Camera Live requires an updated app and private stream")
  bridge_services_in = []
  cp_bytes = Params().get("CarParamsPersistent")
  if cp_bytes is not None:
    with _car_capnp.CarParams.from_bytes(cp_bytes) as CP:
      if CP.notCar and not inCar and cameras:
        bridge_services_in.append("testJoystick")
  # webrtcd owns the streaming lifetime, including ignition transitions.
  wait_for_webrtcd()
  return post_stream_request(StreamRequestBody(sdp, cameras, enabled, bridge_services_in, bridge_services_out, in_car=inCar,
                                                private_live=privateLive, local_address=local_address))


@dispatcher.add_method
def getRouteUploadProgress() -> dict | None:
  from openpilot.system.loggerd.storage_upload_queue import read_progress
  return read_progress()


@dispatcher.add_method(paths=list_of(_string))
def requestRouteUpload(paths: list[str]) -> dict:
  from openpilot.common.hardware.hw import Paths
  from openpilot.system.loggerd.storage_upload_queue import request_uploads
  if not Params().get_bool("StorageUploadEnabled"):
    raise ValueError("Device storage uploads are disabled")
  return request_uploads(Paths.log_root(), paths)


def _json_safe(value: Any) -> Any:
  if isinstance(value, bytes):
    return base64.b64encode(value).decode("utf-8")
  if isinstance(value, (str, int, float, bool)) or value is None:
    return value
  if isinstance(value, dict):
    return {str(k): _json_safe(v) for k, v in value.items()}
  if isinstance(value, list):
    return [_json_safe(v) for v in value]
  return str(value)


def _live_services(sm: messaging.SubMaster) -> dict[str, Any]:
  services: dict[str, Any] = {}
  for service in LIVE_STATE_SERVICES:
    try:
      if service == "modelV2":
        continue  # Used for GPU readiness; never send model geometry over Bluetooth.
      if service in ("gpsLocation", "gpsLocationExternal") and not (sm.alive[service] and sm.valid[service]):
        services[service] = {"hasFix": False, "connected": bool(sm.alive[service])}
        if sm.alive[service]:
          services[service]["sampleMonoTime"] = int(sm.logMonoTime[service]) / 1e9
        continue
      if (service in ("deviceState", "carState", "navInstruction", "selfdriveState", "onroadEvents", "driverMonitoringState", "extrinsicsCalibration")
          and not (sm.alive[service] and sm.valid[service])):
        continue
      if sm.recv_frame[service] > 0:
        data = sm[service]
        services[service] = ([event.to_dict() for event in data]
                             if service == "onroadEvents" else data.to_dict())
        if service == "deviceState":
          services[service]["usbState"] = {"connected": data.usbState.connected}
        if service in ("gpsLocation", "gpsLocationExternal"):
          services[service]["connected"] = True
          services[service]["sampleMonoTime"] = int(sm.logMonoTime[service]) / 1e9
        if service == "driverMonitoringState":
          # Keep Home telemetry small on both transports; no separate polling RPC.
          state = services[service]
          vision = state.get("visionPolicyState", {})
          services[service] = {key: state[key] for key in ("activePolicy", "isRHD", "alertLevel", "lockout", "lockoutMinutesRemaining") if key in state}
          if "visionPolicyState" in state:
            services[service]["visionPolicyState"] = {
              key: vision[key] for key in ("faceDetected", "isDistracted", "awarenessPercent") if key in vision
            }
            services[service]["visionPolicyState"]["pose"] = {
              key: vision["pose"][key] for key in ("pitch", "yaw") if key in vision.get("pose", {})
            }
    except Exception:
      cloudlog.exception("relayd.live_state.service_failed service=%s", service)

  if "deviceState" in services:
    services["deviceState"]["uptime"] = int(time.monotonic())

  for service, fields in LIVE_STATE_FIELDS.items():
    if service in services:
      services[service] = {key: services[service][key] for key in fields if key in services[service]}
  if "managerState" in services:
    services["managerState"] = {"processes": [
      {key: process.get(key) for key in ("name", "running", "shouldBeRunning", "exitCode")}
      for process in services["managerState"].get("processes", []) if process.get("shouldBeRunning") and not process.get("running")
    ]}
  return services


def _saved_calibration(params: Params) -> dict[str, Any] | None:
  raw = params.get("CalibrationParams")
  if not raw or len(raw) > 8192:
    return None
  try:
    with log.Event.from_bytes(raw) as msg:
      if msg.which() != "extrinsicsCalibration" or not msg.valid:
        return None
      cal = msg.extrinsicsCalibration
      if len(cal.rpyCalib) != 3 or len(cal.height) not in (0, 1) or not 0 <= cal.calPerc <= 100:
        return None
      angles, height = list(cal.rpyCalib), list(cal.height)
      if not all(math.isfinite(v) for v in angles + height):
        return None
      return {"calStatus": str(cal.calStatus), "calPerc": cal.calPerc, "rpyCalib": angles, "height": height}
  except (KjException, ValueError):
    return None


def _car_identity(params: Params) -> dict[str, str] | None:
  # Home shows the car brand logo. Read the last car the device identified, also while parked.
  raw = params.get("CarParamsPersistent")
  if not raw or len(raw) > 65536:
    return None
  try:
    with _car_capnp.CarParams.from_bytes(raw) as cp:
      if cp.notCar:
        return None
      return {"brand": str(cp.brand), "fingerprint": str(cp.carFingerprint)}
  except (KjException, ValueError):
    return None


def _live_version() -> dict[str, str]:
  # The live state must not stop when the commit date is unreadable, so it does not use getVersion().
  build_metadata = get_build_metadata()
  return {"fork": FORK, "version": build_metadata.openpilot.version, "remote": build_metadata.openpilot.git_normalized_origin,
          "branch": build_metadata.channel, "commit": build_metadata.openpilot.git_commit, "os": _OS_VERSION}


def _live_state_snapshot(sm: messaging.SubMaster, params: Params) -> dict[str, Any]:
  services = _live_services(sm)
  param_values = {}
  for key in LIVE_STATE_PARAM_KEYS:
    try:
      param_values[key] = _json_safe(params.get(key, return_default=True))
    except Exception:
      cloudlog.exception("relayd.live_state.param_failed key=%s", key)

  return {
    "bootId": _BOOT_ID,
    "ts": time.time(),  # noqa: TID251
    "deviceName": getDeviceName(),
    "version": _live_version(),
    "car": _car_identity(params),
    "params": param_values,
    "software": _software_update_state(params),
    "savedCalibration": _saved_calibration(params) if "extrinsicsCalibration" not in services else None,
    "offroadAlerts": offroad_alerts(params),
  }


def send_peer_payload(to: str, body: dict) -> None:
  if relay_room is not None:
    relay_room.send(to, body)


terminal_manager = TerminalManager(send_peer_payload)


class LiveStateSampler:
  def __init__(self, sm, params):
    self.sm, self.params = sm, params
    self.snapshot = None
    self.updated_at = 0.

  def sample(self):
    now = time.monotonic()
    self.sm.update(0)
    if self.snapshot is None or now - self.updated_at >= 1:
      self.snapshot = _live_state_snapshot(self.sm, self.params)
      self.updated_at = now
    navigation = getNavigationState()
    services = _live_services(self.sm)
    if navigation.get("status") != "ready" or self.sm.logMonoTime["navInstruction"] / 1e9 < navigation.get("publishedAt", 0):
      services.pop("navInstruction", None)
    return {**self.snapshot, "services": services, "sampledAt": now, "gpu": gpu_status(self.sm, self.params),
            "params": {**self.snapshot["params"], "NavDestination": navigation.get("destination")},
            "navigation": navigation, "navigationRequests": NavigationRequests(self.params).pending(), "ignition": ignition_state()}


def live_state_handler(end_event: threading.Event) -> None:
  sampler = LiveStateSampler(messaging.SubMaster(LIVE_STATE_SERVICES), Params())
  while not end_event.is_set():
    started = time.monotonic()
    try:
      room = relay_room
      if room is not None and room.has_subscribers():
        room.publish(sampler.sample())
    except Exception:
      cloudlog.exception("relayd.live_state_handler.exception")
    end_event.wait(max(0., LIVE_STATE_INTERVAL_S - (time.monotonic() - started)))


clock_challenges = ClockChallenges()


def dispatcher_for_peer(sender: str):
  from openpilot.system.asius.local_video import methods as local_video_methods
  return dispatcher | local_video_methods(sender) | NavigationRequests().methods(sender) | {
    "factoryReset": lambda: factory_reset(sender),
    "writeParamValue": lambda **kwargs: parameter_editor.write(sender, **kwargs),
    "getTimeChallenge": lambda: clock_challenges.challenge(sender),
    "syncTime": lambda challenge, unixTimeMs: clock_challenges.sync(sender, challenge, unixTimeMs),
  }


network_rpc_slots = threading.BoundedSemaphore(4)


def handle_rpc(sender: str, body: dict, connection: str, sid: str) -> None:
  room = relay_room
  if room is None:
    return
  if body.get("method") not in BLOCKING_METHODS and body.get("method") not in {"prepareLive", "factoryReset", "startLocalVideo", "startLocalStream"}:
    room.send(connection, json.loads(handle(body, dispatcher_for_peer(sender))), sid)
    return
  # Network preparation and search can block. Keep the relay receiver free.
  if not network_rpc_slots.acquire(blocking=False):
    room.send(connection, {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32000, "message": "Device is busy. Try again."}}, sid)
    return

  def run():
    try:
      room.send(connection, json.loads(handle(body, dispatcher_for_peer(sender))), sid)
    finally:
      network_rpc_slots.release()
  threading.Thread(target=run, daemon=True, name="network-rpc").start()


def handle_peer_message(connection: str, sender: str, body: dict, sid: str) -> None:
  room = relay_room
  if room is None:
    return
  try:
    dongle_id = Params().get("DongleId")
    if body.get("type") == "pair-request":
      if body.get("publicKey") != sender or not verify_pair_token(body.get("pairToken"), dongle_id):
        raise ValueError("Invalid pairing invitation")
      storage_public_key = body.get("storagePublicKey")
      if not isinstance(storage_public_key, str):
        raise ValueError("Invalid recording public key")
      authorize_app(sender, storage_public_key, label=body.get("label") if isinstance(body.get("label"), str) else None)
      room.send(connection, {"type": "pair-response", "publicKey": dongle_id,
                            "device-type": HARDWARE.get_device_type(), "name": getDeviceName()}, sid)
      return
    if sender not in load_authorized_apps():
      return
    if body.get("type") == "event":
      if body.get("name") == "terminal":
        terminal_manager.handle(connection, body.get("payload"))
    elif body.get("method"):
      handle_rpc(sender, body, connection, sid)
  except Exception:
    cloudlog.exception("relayd.websocket.handle_peer_message_failed")


def ws_recv(ws: WebSocket, end_event: threading.Event) -> None:
  last_ping = int(time.monotonic() * 1e9)
  last_ping_sent = 0.0
  while not end_event.is_set():
    try:
      # Cloudflare's hibernating relay answers control pings without an object timer.
      now = time.monotonic()
      if now - last_ping_sent >= 25:
        ws.ping()
        last_ping_sent = now
      opcode, data = ws.recv_data(control_frame=True)
      if opcode == ABNF.OPCODE_TEXT:
        message = json.loads(data.decode("utf-8"))
        if relay_room is not None:
          try:
            relay_room.receive(message)
          except (ValueError, KeyError, TypeError):
            cloudlog.warning("Rejected invalid encrypted relay message")
      elif opcode in (ABNF.OPCODE_PING, ABNF.OPCODE_PONG):
        last_ping = int(time.monotonic() * 1e9)
        Params().put("LastAthenaPingTime", last_ping)
    except WebSocketTimeoutException:
      ns_since_last_ping = int(time.monotonic() * 1e9) - last_ping
      if ns_since_last_ping > RECONNECT_TIMEOUT_S * 1e9:
        cloudlog.exception("relayd.ws_recv.timeout")
        end_event.set()
    except Exception:
      cloudlog.exception("relayd.ws_recv.exception")
      end_event.set()


def ws_send(ws: WebSocket, end_event: threading.Event) -> None:
  while not end_event.is_set():
    try:
      room = relay_room
      if room is None:
        end_event.wait(0.1)
        continue
      room.wakeup.clear()
      data = room.next_message()
      if data is None:
        room.wakeup.wait(1.0)
        continue
      for i in range(0, len(data), WS_FRAME_SIZE):
        frame = data[i:i+WS_FRAME_SIZE]
        last = i + WS_FRAME_SIZE >= len(data)
        opcode = ABNF.OPCODE_TEXT if i == 0 else ABNF.OPCODE_CONT
        ws.send_frame(ABNF.create_frame(frame, opcode, last))
    except Exception:
      cloudlog.exception("relayd.ws_send.exception")
      end_event.set()


@dispatcher.add_method(api=_string, storage=_string)
def setServiceHosts(api: str, storage: str) -> dict:
  from openpilot.system.asius.service_registration import set_service_hosts
  return set_service_hosts(api, storage)


@dispatcher.add_method(challenge=_string, terms=_string)
def getServiceRegistration(challenge: str, terms: str) -> str:
  from openpilot.system.asius.service_registration import registration_proof
  return registration_proof(challenge, terms)


@dispatcher.add_method(version=_string)
def acceptTerms(version: str) -> dict:
  return onboarding.accept(version)


@dispatcher.add_method(version=_string, recordFront=boolean, shareDrivingData=boolean)
def completeTraining(version: str, recordFront: bool, shareDrivingData: bool) -> dict:
  return onboarding.complete(version, recordFront, shareDrivingData)


@dispatcher.add_method
def resetOnboarding() -> dict:
  return onboarding.reset()
