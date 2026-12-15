"""RPC methods shared by the Asius app transports."""

from __future__ import annotations

import base64
import math
import os
import subprocess
import time
from typing import Any, cast

import capnp
from capnp import KjException

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, opendbc_import_path
from openpilot.common.params import Params, ParamKeyType
from openpilot.common.hardware import HARDWARE
from openpilot.common.swaglog import cloudlog
from openpilot.common.version import get_build_metadata, terms_version, training_version
from openpilot.system.athena.rpc import Dispatcher, boolean, dict_of, either, integer, list_of, number, one_of, regex
from openpilot.system.webrtc.in_car import gpu_status, offroad_alerts
from openpilot.system.asius.param_editor import ParameterEditor
from openpilot.system.asius.onboarding import Onboarding, onboarding_status
from openpilot.system.asius.navigation import (getNavigationPreview, getNavigationRoute, getNavigationState, getRecentNavDestinations,
                                               previewNavigation, retrieveNavigationLocation, searchNavigation, setNavDestination)
from openpilot.system.asius.navigation_proxy import NavigationRequests

# Load car.capnp directly without importing opendbc.car (which pulls in numpy).
_car_capnp = capnp.load(os.path.join(opendbc_import_path, "car.capnp"), imports=[opendbc_import_path])
try:
  _OS_VERSION = HARDWARE.get_os_version() or ""
except OSError:
  _OS_VERSION = ""


LIVE_STATE_INTERVAL_S = 0.2
FORK = "openpilot"  # Stable software identity for app controls.
SAVE_PARAMS_BLOCKED_KEYS = {
  "AccessToken",
  "ApiEnabled",
  "ApiHost",
  "HasAcceptedTerms",
  "CompletedTrainingVersion",
  "AthenadUploadQueue",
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
  "ApiEnabled", "ApiHost", "HasAcceptedTerms", "CompletedTrainingVersion",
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
      if value is None:
        params.remove(key)
        results[key] = "ok: removed"
      else:
        params.put(key, value, block=True)
        results[key] = "ok"
    except Exception as e:
      results[key] = f"error: {e}"

  return results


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


def _signal_updated(signal_name: str) -> dict[str, int | str]:
  result = subprocess.run(["pkill", f"-{signal_name}", "-f", "openpilot.system.updated.updated"], check=False)
  if result.returncode != 0:
    raise RuntimeError("Updater is unavailable. Retry when openpilot is offroad.")
  return {"success": 1}


@dispatcher.add_method
def checkSoftwareUpdate() -> dict[str, int | str]:
  return _signal_updated("SIGUSR1")


@dispatcher.add_method
def downloadSoftwareUpdate() -> dict[str, int | str]:
  return _signal_updated("SIGHUP")


@dispatcher.add_method(branch=_string)
def setUpdateBranch(branch: str) -> dict[str, int | str]:
  branch = branch.strip()
  if not branch:
    return {"success": 0, "error": "branch is required"}
  Params().put("UpdaterTargetBranch", branch, block=True)
  return checkSoftwareUpdate()


@dispatcher.add_method
def installSoftwareUpdate() -> dict[str, int]:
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
    "version": _live_version(),
    "car": _car_identity(params),
    "params": param_values,
    "softwareUpdate": _software_update_state(params),
    "onboarding": onboarding_status(params),
    "savedCalibration": _saved_calibration(params) if "extrinsicsCalibration" not in services else None,
    "offroadAlerts": offroad_alerts(params),
  }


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
            "navigation": navigation, "navigationRequests": NavigationRequests(self.params).pending()}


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
