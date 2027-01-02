"""RPC methods shared by the Asius app transports."""

from __future__ import annotations

import base64
from functools import lru_cache
import inspect
import math
import os
import subprocess
import time
from typing import Any, cast

import fastcapnp as capnp
from fastcapnp import KjException

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, opendbc_import_path
from openpilot.common.params import Params, ParamKeyType
from openpilot.common.hardware import ASIUS_HARDWARE, HARDWARE
from openpilot.common.swaglog import cloudlog
from openpilot.common.version import get_build_metadata
from openpilot.system.athena.rpc import Dispatcher, boolean, dict_of, either, integer, list_of, number, one_of, regex, struct
from openpilot.system.webrtc.in_car import offroad_alerts
from openpilot.system.asius.onboarding import Onboarding, onboarding_content, onboarding_status
from openpilot.system.asius.navigation import (RouteStore, getNavigationRoute, getRecentNavigationDestinations,
                                               previewNavigation, retrieveNavigationLocation, searchNavigation, setNavigationDestination)
from openpilot.system.asius.http_proxy import ProxyRequests

# Load car.capnp directly without importing opendbc.car (which pulls in numpy).
_car_capnp = capnp.load(os.path.join(opendbc_import_path, "car.capnp"), imports=[opendbc_import_path])
try:
  _OS_VERSION = HARDWARE.get_os_version() or ""
except OSError:
  _OS_VERSION = ""


FORK = "openpilot"  # Stable software identity for app controls.
SAVE_PARAMS_BLOCKED_KEYS = {
  "AccessToken",
  "HasAcceptedTerms",
  "CompletedTrainingVersion",
  "AthenadUploadQueue",
  "DongleId",
  "GithubSshKeys",
  "GithubUsername",
  "StorageHost",
  "StorageUploadEnabled",
  "StorageUploadState",
  "HardwareSerial",
  "IsOffroad",
  "LastAthenaPingTime",
  "SecOCKey",
  "SshEnabled",
  "AthenadPid",
}
RELEASE_BLOCKED_PARAM_KEYS = frozenset({
  "AlphaLongitudinalEnabled",
  "JoystickDebugMode",
  "LongitudinalManeuverMode",
  "LateralManeuverMode",
})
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
]
LIVE_STATE_PARAM_KEYS = [
  "NavigationEnabled",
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
  "JoystickDebugMode",
  "LongitudinalManeuverMode",
  "LateralManeuverMode",
  "AlphaLongitudinalEnabled",
  "ShowDebugInfo",
]


class _AsiusDispatcher(Dispatcher):
  """Dispatcher allowing RPC methods that take a `name` parameter (e.g. previewNavigation)."""
  def add_method(self, f=None, **validators):  # type: ignore[override]
    def decorator(fn):
      method = getattr(fn, '__name__', repr(fn))
      sig = inspect.signature(fn)
      if set(sig.parameters) != set(validators):
        raise TypeError(f"{method}: params {sorted(sig.parameters)} need exactly one validator each, got {sorted(validators)}")

      def validated(*args, **kwargs):
        for k, v in sig.bind(*args, **kwargs).arguments.items():
          if not validators[k](v):
            raise TypeError(f"invalid param: {k}")
        return fn(*args, **kwargs)

      dict.__setitem__(self, method, validated)
      return fn
    return decorator(f) if f is not None else decorator


dispatcher = _AsiusDispatcher()
_onboarding = Onboarding()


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


dispatcher.add_method(getMessage, service=one_of(*messaging.SERVICE_LIST), timeout=integer(0, 10_000))
dispatcher.add_method(setNavigationDestination, destination=either(
  one_of(None),
  struct(
    {"latitude": number(-90, 90), "longitude": number(-180, 180), "name": _string, "address": _string},
    {"previewRevision": either(one_of(None), _string), "routeIndex": either(one_of(None), integer(0, 2**31 - 1))},
  ),
))
dispatcher.add_method(getNavigationRoute, revision=_string, offset=integer(0, 2**31 - 1), preview=boolean)
dispatcher.add_method(previewNavigation, latitude=number(-90, 90), longitude=number(-180, 180), name=_string, address=_string)
dispatcher.add_method(searchNavigation, query=_string, session=_string, latitude=either(one_of(None), number(-90, 90)),
                      longitude=either(one_of(None), number(-180, 180)), language=_string)
dispatcher.add_method(retrieveNavigationLocation, mapboxId=_string, session=_string)
dispatcher.add_method(getRecentNavigationDestinations)

# These values already have dedicated read access. Their writes stay restricted.
READ_PARAMS_BLOCKED_KEYS = SAVE_PARAMS_BLOCKED_KEYS - {
  "HasAcceptedTerms", "CompletedTrainingVersion", "StorageHost", "StorageUploadEnabled",
}


def _read_params(params: Params, names: list[str], *, skip_errors: bool = False) -> dict[str, Any]:
  import datetime

  result: dict[str, Any] = {}
  for name in dict.fromkeys(names):
    params.check_key(name)
    if name in READ_PARAMS_BLOCKED_KEYS or params.get_type(name) == ParamKeyType.BYTES:
      continue
    try:
      value = params.get(name)
    except (TypeError, ValueError, OverflowError):
      if skip_errors:
        continue
      raise
    result[name] = value.timestamp() if isinstance(value, datetime.datetime) else value
  return result


@dispatcher.add_method(names=either(one_of(None), list_of(_string)))
def getParams(names: list[str] | None = None) -> dict[str, Any]:
  store = Params()
  if names is None:
    keys = sorted(key.decode("utf-8") if isinstance(key, bytes) else key for key in store.all_keys())
    return _read_params(store, keys, skip_errors=True)
  if len(names) > 256:
    raise ValueError("Expected a list of up to 256 parameter names")
  return _read_params(store, names)


@dispatcher.add_method(params=dict_of(_string, _json_value))
def setParams(params: dict[str, str | bool | int | float | dict | list | None]) -> None:
  """Write all given params or fail before the first write. null removes a param."""
  store = Params()
  blocked = sorted(key for key in params if key in SAVE_PARAMS_BLOCKED_KEYS)
  if blocked:
    raise ValueError(f"Read-only params: {', '.join(blocked)}")
  if store.get_bool("IsReleaseBranch"):
    release_blocked = sorted(key for key in params if key in RELEASE_BLOCKED_PARAM_KEYS)
    if release_blocked:
      raise ValueError(f"Release-blocked params: {', '.join(release_blocked)}")
  for key in params:
    store.check_key(key)
  for key, value in params.items():
    if value is None:
      store.remove(key)
    else:
      store.put(key, value, block=True)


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
  return state


def _signal_updated(signal_name: str) -> None:
  proc = "openpilot.system.updated.manual" if ASIUS_HARDWARE else "openpilot.system.updated.updated"
  result = subprocess.run(["pkill", f"-{signal_name}", "-f", proc], check=False)
  if result.returncode != 0:
    raise RuntimeError("Updater is not running yet. Wait a moment and try again.")


@dispatcher.add_method
def checkSoftwareUpdate() -> None:
  _signal_updated("SIGUSR1")


@dispatcher.add_method
def downloadSoftwareUpdate() -> None:
  _signal_updated("SIGHUP")


@dispatcher.add_method(branch=_string)
def setUpdateBranch(branch: str) -> None:
  branch = branch.strip()
  if not branch:
    raise ValueError("Branch is required")
  Params().put("UpdaterTargetBranch", branch, block=True)
  checkSoftwareUpdate()


@dispatcher.add_method
def installSoftwareUpdate() -> None:
  from openpilot.system.updated.install import request_install
  request_install()


@dispatcher.add_method(phoneOnline=boolean)
def prepareLive(phoneOnline: bool = True) -> dict:
  from openpilot.system.asius.turn import prepare_live
  from openpilot.system.asius.vamos import touch_webrtcd_demand
  if phoneOnline:
    touch_webrtcd_demand()
  return prepare_live(phoneOnline)


STREAM_VALIDATORS = {"sdp": regex(r'[\x20-\x7e\r\n]*'), "cameras": list_of(one_of("road", "wideRoad", "driver")),
                     "bridgeServicesOut": list_of(one_of(*messaging.SERVICE_LIST)), "enabled": boolean, "inCar": boolean}


def stream_method(owner: str, role: str):
  """startStream for one caller. Only the write role sends messages into the car (testJoystick)."""
  from openpilot.system.asius import local_video
  local = Dispatcher()

  @local.add_method(sdp=STREAM_VALIDATORS["sdp"], cameras=STREAM_VALIDATORS["cameras"],
                    bridgeServicesOut=STREAM_VALIDATORS["bridgeServicesOut"], enabled=STREAM_VALIDATORS["enabled"],
                    inCar=STREAM_VALIDATORS["inCar"], lease=either(one_of(None), local_video.LEASE))
  def startStream(sdp: str, cameras: list[str], bridgeServicesOut: list[str], enabled: bool = True,
                  inCar: bool = False, lease: str | None = None) -> dict:
    local_address = None
    if lease is not None:
      valid_video = len(cameras) == 1 and not bridgeServicesOut and inCar
      valid_can = not cameras and not inCar and bool(bridgeServicesOut) and set(bridgeServicesOut) <= {"can", "carParams"}
      if not (valid_video or valid_can):
        raise ValueError("Local stream requires one in-car camera or live CAN only")
      local_address = local_video.wifi(owner, 'check', lease)['address']
    return start_stream(sdp, cameras, bridgeServicesOut, enabled, inCar, local_address=local_address, role=role)

  return local["startStream"]


def start_stream(sdp: str, cameras: list[str], bridge_services_out: list[str], enabled: bool = True,
                 inCar: bool = False, local_address: str | None = None, role: str = "write") -> dict:
  from openpilot.system.asius.webrtcd import StreamRequestBody, post_stream_request, wait_for_webrtcd
  if len(set(cameras)) != len(cameras):
    raise ValueError("cameras must contain unique road, wideRoad or driver names")
  bridge_services_in = []
  cp_bytes = Params().get("CarParamsPersistent")
  if cp_bytes is not None:
    with _car_capnp.CarParams.from_bytes(cp_bytes) as CP:
      if CP.notCar and not inCar and cameras and role == "write":
        bridge_services_in.append("testJoystick")
  # webrtcd owns the streaming lifetime, including ignition transitions.
  wait_for_webrtcd()
  return post_stream_request(StreamRequestBody(sdp, cameras, enabled, bridge_services_in, bridge_services_out, in_car=inCar,
                                                local_address=local_address))


def _upload_shm_dir():
  from pathlib import Path
  from openpilot.common.hardware.hw import Paths
  path = Path(Paths.shm_path()) / f"asius-{os.getuid()}"
  path.mkdir(mode=0o700, parents=True, exist_ok=True)
  try:
    os.chmod(path, 0o700)
  except OSError:
    pass
  return path


def _xattr_is_set(path, name: str) -> bool:
  import errno
  try:
    return os.getxattr(path, name, follow_symlinks=False) == b"1"
  except OSError as error:
    if error.errno in (errno.ENODATA, getattr(errno, "ENOATTR", errno.ENODATA)):
      return False
    raise


@dispatcher.add_method
def getRouteUploadProgress() -> dict | None:
  import json
  from pathlib import Path
  from openpilot.common.hardware.hw import Paths
  status_path = Path(Paths.shm_path()) / f"asius-{os.getuid()}" / "upload-progress.json"
  try:
    value = json.loads(status_path.read_text())
    return value if 0 <= time.monotonic() - value["updated"] < 180 else None
  except (OSError, ValueError, KeyError):
    return None


@dispatcher.add_method(paths=list_of(_string))
def requestRouteUpload(paths: list[str]) -> dict:
  import errno
  from pathlib import Path
  from openpilot.common.hardware.hw import Paths
  from openpilot.common.utils import atomic_write
  from openpilot.system.loggerd.route_summary import ROUTE_FILES, ROUTE_SEGMENT_RE
  if not Params().get_bool("StorageUploadEnabled"):
    raise ValueError("Device storage uploads are disabled")
  if not isinstance(paths, list) or not 0 < len(paths) <= 256:
    raise ValueError("request between 1 and 256 recording files")
  root = Path(Paths.log_root()).resolve()
  validated: dict[str, Path] = {}
  for relative in paths:
    if not isinstance(relative, str):
      raise ValueError("invalid recording path")
    parts = relative.split("/")
    if len(parts) != 2 or not ROUTE_SEGMENT_RE.fullmatch(parts[0]) or parts[1] not in ROUTE_FILES:
      raise ValueError("invalid recording path")
    path = root.joinpath(*parts)
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
      raise ValueError("recording is unavailable")
    if any(path.parent.glob("*.lock")):
      raise ValueError("recording is still being written")
    if not 0 < path.stat().st_size <= 128 * 1024 * 1024:
      raise ValueError("recording size is not supported")
    validated[relative] = path
  result: dict[str, list[str]] = {"queued": [], "uploaded": []}
  for relative, path in validated.items():
    if _xattr_is_set(path, "user.upload"):
      result["uploaded"].append(relative)
    else:
      try:
        os.removexattr(path, "user.asius_upload_error", follow_symlinks=False)
      except OSError as error:
        if error.errno not in (errno.ENODATA, getattr(errno, "ENOATTR", errno.ENODATA)):
          raise
      os.setxattr(path, "user.asius_upload_requested", b"1", follow_symlinks=False)
      result["queued"].append(relative)
  if result["queued"]:
    try:
      stamp = _upload_shm_dir() / "upload-requests.stamp"
      with atomic_write(str(stamp), mode="wb", overwrite=True) as stream:
        stream.write(str(time.monotonic_ns()).encode())
      os.chmod(stamp, 0o600)
    except OSError:
      pass
  return result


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


_MISSING = object()
_LIVE_STATE_EXTRACT_FIELDS = {
  "deviceState": ("started", "deviceType", "thermalStatus", "fanSpeedRpm", "networkType", "networkStrength", "cpuTempC",
                  "gpuTempC", "memoryTempC", "freeSpacePercent", "memoryUsagePercent", "somPowerDrawW", "powerDrawW"),
  "carState": ("vEgo", "vEgoCluster", "vCruiseCluster", "gearShifter", "canValid"),
  "peripheralState": ("pandaType", "voltage", "current"),
  "extrinsicsCalibration": ("calStatus", "calPerc", "rpyCalib", "height"),
  "gpsLocation": ("hasFix", "latitude", "longitude", "horizontalAccuracy", "source", "unixTimestampMillis",
                  "speed", "bearingDeg", "bearingAccuracyDeg"),
  "gpsLocationExternal": ("hasFix", "latitude", "longitude", "horizontalAccuracy", "source", "unixTimestampMillis",
                          "speed", "bearingDeg", "bearingAccuracyDeg"),
  "navInstruction": ("maneuverPrimaryText", "maneuverSecondaryText", "maneuverType", "maneuverModifier",
                     "maneuverDistance", "distanceRemaining", "timeRemaining"),
  "selfdriveState": ("enabled", "active", "engageable", "alertText1", "alertText2", "alertStatus", "alertSize", "alertType"),
}


def _extract_capnp_fields(data: Any, fields: tuple[str, ...]) -> dict[str, Any]:
  out: dict[str, Any] = {}
  for k in fields:
    v: Any = getattr(data, k, _MISSING)
    if v is _MISSING:
      continue
    if isinstance(v, (bool, int, float, str)) or v is None:
      out[k] = v
    elif isinstance(v, bytes):
      out[k] = base64.b64encode(v).decode("utf-8")
    elif callable(getattr(v, "to_dict", None)):
      out[k] = _json_safe(v.to_dict())
    elif hasattr(v, "__iter__"):
      out[k] = [_json_safe(item) for item in cast(Any, v)]
    else:
      out[k] = str(v)
  return out


def _live_services(sm: messaging.SubMaster,
                   cache: dict[str, tuple[tuple[int, bool, bool, bool], Any]] | None = None) -> dict[str, Any]:
  services: dict[str, Any] = {}
  for service in LIVE_STATE_SERVICES:
    try:
      alive = bool(sm.alive[service])
      valid = bool(sm.valid[service])
      seen = sm.recv_frame[service] > 0
      key = (int(sm.logMonoTime[service]), alive, valid, seen)
      if cache is not None and (cached := cache.get(service)) is not None and cached[0] == key:
        if cached[1] is not None:
          services[service] = dict(cached[1]) if service == "deviceState" else cached[1]
        continue
      entry: Any = None
      if service in ("gpsLocation", "gpsLocationExternal") and not (alive and valid):
        gps_entry: dict[str, Any] = {"hasFix": False, "connected": alive}
        if alive:
          gps_entry["sampleMonoTime"] = int(sm.logMonoTime[service]) / 1e9
        entry = gps_entry
      elif (service in ("deviceState", "carState", "navInstruction", "selfdriveState", "onroadEvents", "extrinsicsCalibration")
            and not (alive and valid)):
        entry = None
      elif service == "driverMonitoringState" and not alive:
        # Offroad, dmonitoringd runs only for the driver view and its car inputs are dead, so the message is never valid.
        # The face result comes from the driver model alone; the app setup check needs it, also over Bluetooth only.
        entry = None
      elif seen:
        data = sm[service]
        if service == "onroadEvents":
          entry = _json_safe([event.to_dict() for event in data])
        elif service == "managerState":
          entry = {"processes": [
            {"name": str(p.name), "running": bool(p.running), "shouldBeRunning": bool(p.shouldBeRunning), "exitCode": int(p.exitCode)}
            for p in data.processes if p.shouldBeRunning and not p.running
          ]}
        elif service == "driverMonitoringState":
          # Keep Home telemetry small on both transports; no separate polling RPC.
          d = _extract_capnp_fields(data, ("activePolicy", "isRHD", "alertLevel", "lockout", "lockoutMinutesRemaining"))
          if hasattr(data, "visionPolicyState"):
            vision = data.visionPolicyState
            d["visionPolicyState"] = {
              **_extract_capnp_fields(vision, ("faceDetected", "isDistracted", "awarenessPercent")),
              "pose": _extract_capnp_fields(vision.pose, ("pitch", "yaw")) if hasattr(vision, "pose") else {},
            }
          entry = d
        elif (extract_fields := _LIVE_STATE_EXTRACT_FIELDS.get(service)) is not None:
          d = _extract_capnp_fields(data, extract_fields)
          if service == "deviceState":
            d["usbState"] = {"connected": bool(data.usbState.connected)}
          elif service in ("gpsLocation", "gpsLocationExternal"):
            d["connected"] = True
            d["sampleMonoTime"] = int(sm.logMonoTime[service]) / 1e9
          entry = d
        else:
          entry = _json_safe(data.to_dict())
      if cache is not None:
        cache[service] = (key, entry)
      if entry is not None:
        services[service] = dict(entry) if service == "deviceState" else entry
    except Exception:
      cloudlog.exception("relayd.live_state.service_failed service=%s", service)

  if "deviceState" in services:
    services["deviceState"]["uptime"] = int(time.monotonic())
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


_car_identity_cache: tuple[bytes, dict[str, str] | None] | None = None


def _car_identity(params: Params) -> dict[str, str] | None:
  global _car_identity_cache
  # Home shows the car brand logo. Read the last car the device identified, also while parked.
  raw = params.get("CarParamsPersistent")
  if not raw or len(raw) > 65536:
    _car_identity_cache = None
    return None
  if _car_identity_cache is not None and _car_identity_cache[0] == raw:
    return _car_identity_cache[1]
  try:
    with _car_capnp.CarParams.from_bytes(raw) as cp:
      result = None if cp.notCar else {"brand": str(cp.brand), "fingerprint": str(cp.carFingerprint)}
  except (KjException, ValueError):
    result = None
  _car_identity_cache = (raw, result)
  return result


@lru_cache(maxsize=1)
def _live_version() -> dict[str, str]:
  # The live state must not stop when the commit date is unreadable, so it does not use getVersion().
  build_metadata = get_build_metadata()
  return {"fork": FORK, "version": build_metadata.openpilot.version, "remote": build_metadata.openpilot.git_normalized_origin,
          "branch": build_metadata.channel, "commit": build_metadata.openpilot.git_commit, "os": _OS_VERSION}


def _live_state_snapshot(sm: messaging.SubMaster, params: Params) -> dict[str, Any]:
  has_live_cal = bool(sm.alive["extrinsicsCalibration"] and sm.valid["extrinsicsCalibration"] and sm.recv_frame["extrinsicsCalibration"] > 0)
  param_values = {}
  for key in LIVE_STATE_PARAM_KEYS:
    try:
      param_values[key] = _json_safe(params.get(key, return_default=True))
    except Exception:
      cloudlog.exception("relayd.live_state.param_failed key=%s", key)

  return {
    "version": _live_version(),
    "car": _car_identity(params),
    "params": param_values,
    "softwareUpdate": _software_update_state(params),
    "onboarding": onboarding_status(params),
    "savedCalibration": _saved_calibration(params) if not has_live_cal else None,
    "offroadAlerts": offroad_alerts(params),
  }


class LiveStateSampler:
  def __init__(self, sm, params):
    self.sm, self.params = sm, params
    self.snapshot = None
    self.updated_at = 0.
    self._service_cache: dict[str, tuple[tuple[int, bool, bool, bool], Any]] = {}
    self._params_dir_key: tuple[int, int, bool] | None = None
    self._snapshot_dir_key: tuple[int, int, bool] | None = None
    self._route_store = RouteStore(params)
    self._proxy_requests = ProxyRequests(params)
    self._navigation: dict[str, Any] | None = None
    self._http_requests: list[str] | None = None
    self.is_live_streaming = False

  def _params_state_key(self) -> tuple[int, int, bool] | None:
    has_live_cal = bool(self.sm.alive["extrinsicsCalibration"] and self.sm.valid["extrinsicsCalibration"]
                        and self.sm.recv_frame["extrinsicsCalibration"] > 0)
    try:
      st = os.stat(self.params.get_param_path())
      return (st.st_ino, st.st_mtime_ns, has_live_cal)
    except (AttributeError, OSError, TypeError):
      return None

  def sample(self):
    now = time.monotonic()
    self.sm.update(0)
    dir_key = self._params_state_key()
    params_changed = dir_key is None or dir_key != self._params_dir_key
    snapshot_dirty = self.snapshot is None or dir_key is None or dir_key != self._snapshot_dir_key
    if self.snapshot is None or (snapshot_dirty and now - self.updated_at >= 1):
      self.snapshot = _json_safe(_live_state_snapshot(self.sm, self.params))
      self.updated_at = now
      self._snapshot_dir_key = dir_key
    if self._navigation is None or params_changed:
      self._navigation = _json_safe(self._route_store.state())
      self.is_live_streaming = bool(self.params.get_bool("IsLiveStreaming"))
      self._params_dir_key = dir_key
    self._http_requests = self._proxy_requests.pending()
    navigation = self._navigation
    services = _live_services(self.sm, self._service_cache)
    if navigation.get("status") != "ready" or self.sm.logMonoTime["navInstruction"] / 1e9 < navigation.get("publishedAt", 0):
      services.pop("navInstruction", None)
    return {**self.snapshot, "services": services, "sampledAt": now,
            "params": {**self.snapshot["params"], "NavDestination": navigation.get("destination")},
            "navigation": navigation, "httpRequests": self._http_requests}


@dispatcher.add_method(storage=_string, terms=either(one_of(None), _string), verification=either(one_of(None), _string))
def setStorageHost(storage: str, terms: str | None = None, verification: str | None = None) -> dict:
  """Sets the storage server host and optionally registers the device with Asius services.
  verification: the Turnstile token that the app got for this device. A new registration needs it."""
  from openpilot.system.asius.service_registration import set_storage_host
  return set_storage_host(storage, terms, verification=verification)


@dispatcher.add_method
def getOnboarding() -> dict:
  return onboarding_content()


@dispatcher.add_method(onboarding=either(
  one_of(None),
  struct({}, {"termsVersion": _string, "trainingVersion": _string, "recordFront": boolean}),
))
def setOnboarding(onboarding: dict | None = None) -> dict:
  if onboarding is None:
    return _onboarding.reset()
  terms = onboarding.get("termsVersion")
  training = onboarding.get("trainingVersion")
  if terms is None and training is None:
    raise ValueError("Provide termsVersion or trainingVersion")
  status = None
  if terms is not None:
    status = _onboarding.accept(terms)
  if training is not None:
    if "recordFront" not in onboarding or not isinstance(onboarding["recordFront"], bool):
      raise ValueError("recordFront is required with trainingVersion")
    status = _onboarding.complete(training, onboarding["recordFront"])
  assert status is not None
  return status
