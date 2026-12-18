import os
import operator
import platform

from opendbc.car.structs import car
from openpilot.common.params import Params
from openpilot.common.hardware import ASIUS_HARDWARE, COMMA_HARDWARE, PC
from openpilot.system.manager.process import PythonProcess, NativeProcess, DaemonProcess

WEBCAM = os.getenv("USE_WEBCAM") is not None
FAKE = os.getenv("FAKE_HARDWARE") == "1" or os.path.exists(os.getenv("ASIUS_FAKE_FLAG", "/data/fake_hardware"))
# Asius: a Dragon runs the stock loops of modeld and dmonitoringmodeld with its models on the NPU
NPU_OR_MODELD = "npu" if ASIUS_HARDWARE else "modeld"

def offroad_camera_ready() -> bool:
  # hardwared restores these CPUs asynchronously when a headless preview starts.
  return not ASIUS_HARDWARE or {6, 7}.issubset(os.sched_getaffinity(0))

def driverview(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started or (params.get_bool("IsDriverViewEnabled") and offroad_camera_ready())

def sound(started: bool, params: Params, CP: car.CarParams) -> bool:
  from openpilot.system.asius.vamos import read_announcement, read_confirmation
  return (driverview(started, params, CP) or params.get_bool("VoiceAlertsEnabled") or
          read_confirmation() is not None or read_announcement() is not None)

def notcar(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and CP.notCar

def iscar(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and not CP.notCar

def logging(started: bool, params: Params, CP: car.CarParams) -> bool:
  run = (not CP.notCar) or not params.get_bool("DisableLogging")
  return started and run

def ublox_available() -> bool:
  return os.path.exists('/dev/ttyHS0') and not os.path.exists('/persist/comma/use-quectel-gps')

def ublox(started: bool, params: Params, CP: car.CarParams) -> bool:
  use_ublox = ublox_available()
  if use_ublox != params.get_bool("UbloxAvailable"):
    params.put_bool("UbloxAvailable", use_ublox, block=True)
  return started and use_ublox

def joystick(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and params.get_bool("JoystickDebugMode")

def not_joystick(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and not params.get_bool("JoystickDebugMode")

def long_maneuver(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and params.get_bool("LongitudinalManeuverMode")

def lat_maneuver(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and params.get_bool("LateralManeuverMode")

def not_long_maneuver(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and not params.get_bool("LongitudinalManeuverMode")

def qcomgps(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and not ublox_available()

def always_run(started: bool, params: Params, CP: car.CarParams) -> bool:
  return True

def only_onroad(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started

def navigation(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started and params.get_bool("NavigationEnabled")

def navd(started: bool, params: Params, CP: car.CarParams) -> bool:
  # Asius v0 has no screen. navd also serves the app there, on every drive and offroad when navigation is on.
  if ASIUS_HARDWARE:
    return started or params.get_bool("NavigationEnabled")
  return navigation(started, params, CP)

def only_offroad(started: bool, params: Params, CP: car.CarParams) -> bool:
  return not started

def livestream(started: bool, params: Params, CP: car.CarParams) -> bool:
  return params.get_bool("IsLiveStreaming") and (started or offroad_camera_ready())

def storage_upload(started: bool, params: Params, CP: car.CarParams) -> bool:
  return not PC and params.get_bool("StorageUploadEnabled")

def or_(*fns):
  return lambda *args: operator.or_(*(fn(*args) for fn in fns))

def and_(*fns):
  return lambda *args: operator.and_(*(fn(*args) for fn in fns))

procs = [
  DaemonProcess("manage_athenad", "openpilot.system.athena.manage_athenad", "AthenadPid", always_run, enabled=False),
  PythonProcess("appd", "openpilot.system.asius.appd", always_run, enabled=ASIUS_HARDWARE),

  NativeProcess("loggerd", "openpilot/system/loggerd", ["./loggerd"], logging),
  NativeProcess("encoderd", "openpilot/system/loggerd", ["./encoderd"], logging if ASIUS_HARDWARE else only_onroad),
  NativeProcess("stream_encoderd", "openpilot/system/loggerd", ["./encoderd", "--stream"], or_(livestream, notcar)),
  PythonProcess("logmessaged", "openpilot.system.logmessaged", always_run),

  (PythonProcess("camerad", "openpilot.system.fake.fake_cameras", or_(driverview, livestream)) if FAKE
   else NativeProcess("camerad", "openpilot/system/camerad", ["./camerad"], or_(driverview, livestream), enabled=not WEBCAM)),
  PythonProcess("webcamerad", "openpilot.system.camerad.webcam.camerad", driverview, enabled=WEBCAM and not FAKE),
  PythonProcess("proclogd", "openpilot.system.proclogd", only_onroad, enabled=platform.system() != "Darwin"),
  PythonProcess("journald", "openpilot.system.journald", only_onroad, platform.system() != "Darwin"),
  PythonProcess("micd", "openpilot.system.micd", iscar, enabled=not FAKE),
  PythonProcess("timed", "openpilot.system.timed", always_run, enabled=not PC),

  PythonProcess("modeld", f"openpilot.selfdrive.{NPU_OR_MODELD}.modeld", only_onroad),
  PythonProcess("navd", "openpilot.selfdrive.v0.navd" if ASIUS_HARDWARE else "openpilot.selfdrive.navigation.navd", navd),
  PythonProcess("mapsd", "openpilot.selfdrive.navigation.mapsd", navigation, enabled=not ASIUS_HARDWARE and not FAKE),
  PythonProcess("dmonitoringmodeld", f"openpilot.selfdrive.{NPU_OR_MODELD}.dmonitoringmodeld", driverview, enabled=(WEBCAM or not PC)),

  PythonProcess("sensord", "openpilot.system.fake.fake_sensors" if FAKE else "openpilot.system.sensord.sensord", only_onroad, enabled=not PC),
  PythonProcess("ui", "openpilot.selfdrive.ui.ui", always_run, enabled=not ASIUS_HARDWARE),
  PythonProcess("soundd", "openpilot.system.fake.fake_speakers" if FAKE else "openpilot.selfdrive.ui.soundd", always_run if FAKE else sound),
  PythonProcess("ledd", "openpilot.system.fake.fake_leds" if FAKE else "openpilot.selfdrive.v0.ledd", always_run, enabled=ASIUS_HARDWARE),
  PythonProcess("locationd", "openpilot.selfdrive.locationd.locationd", only_onroad),
  NativeProcess("_pandad", "openpilot/selfdrive/pandad", ["./pandad"], always_run, enabled=False),
  PythonProcess("calibrationd", "openpilot.selfdrive.locationd.calibrationd", only_onroad, enabled=not FAKE),
  PythonProcess("torqued", "openpilot.selfdrive.locationd.torqued", only_onroad, enabled=not FAKE),
  PythonProcess("controlsd", "openpilot.selfdrive.controls.controlsd", and_(not_joystick, iscar), enabled=not FAKE),
  PythonProcess("joystickd", "openpilot.tools.joystick.joystickd", or_(joystick, notcar), enabled=not FAKE),
  PythonProcess("selfdrived", "openpilot.selfdrive.selfdrived.selfdrived", only_onroad, enabled=not FAKE),
  PythonProcess("card", "openpilot.selfdrive.car.card", only_onroad, enabled=not FAKE),
  PythonProcess("deleter", "openpilot.system.loggerd.deleter", always_run),
  PythonProcess("dmonitoringd", "openpilot.selfdrive.monitoring.dmonitoringd", driverview, enabled=(WEBCAM or not PC)),
  PythonProcess("qcomgpsd", "openpilot.system.qcomgpsd.qcomgpsd", qcomgps, enabled=COMMA_HARDWARE and not FAKE),
  PythonProcess("pandad", "openpilot.system.fake.fake_panda" if FAKE else "openpilot.selfdrive.pandad.pandad", always_run),
  PythonProcess("paramsd", "openpilot.selfdrive.locationd.paramsd", only_onroad),
  PythonProcess("lagd", "openpilot.selfdrive.locationd.lagd", only_onroad),
  PythonProcess("ubloxd", "openpilot.system.ubloxd.ubloxd", ublox, enabled=COMMA_HARDWARE and not FAKE),
  PythonProcess("pigeond", "openpilot.system.ubloxd.pigeond", ublox, enabled=COMMA_HARDWARE and not FAKE),
  PythonProcess("m10d", "openpilot.system.fake.fake_gps" if FAKE else "openpilot.system.ubloxd.m10d", always_run, enabled=ASIUS_HARDWARE),
  PythonProcess("plannerd", "openpilot.selfdrive.controls.plannerd", not_long_maneuver, enabled=not FAKE),
  PythonProcess("maneuversd", "openpilot.tools.longitudinal_maneuvers.maneuversd", long_maneuver, enabled=not FAKE),
  PythonProcess("lateral_maneuversd", "openpilot.tools.lateral_maneuvers.lateral_maneuversd", lat_maneuver, enabled=not FAKE),
  PythonProcess("radard", "openpilot.selfdrive.controls.radard", only_onroad, enabled=not FAKE),
  PythonProcess("fake_car", "openpilot.system.fake.fake_car", or_(only_onroad, driverview), enabled=FAKE),
  PythonProcess("hardwared", "openpilot.system.hardware.hardwared", always_run),
  PythonProcess("tombstoned", "openpilot.system.tombstoned", always_run, enabled=not PC),
  PythonProcess("updated", "openpilot.system.updated.updated", only_offroad, enabled=not PC),
  PythonProcess("uploader", "openpilot.system.loggerd.uploader", always_run, enabled=False),
  PythonProcess("route_summaryd", "openpilot.system.loggerd.route_summary", always_run),
  PythonProcess("storage_uploader", "openpilot.system.loggerd.storage_uploader", storage_upload),

  # debug procs
  PythonProcess("webrtcd", "openpilot.system.webrtc.webrtcd", always_run),
  PythonProcess("joystick", "openpilot.tools.joystick.joystick_control", and_(joystick, iscar)),
]

managed_processes = {p.name: p for p in procs}
