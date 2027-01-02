"""Asius changes to the manager process list. process_config.py calls apply_asius_procs() on the stock list."""
import importlib
import os
import sys
from collections.abc import Sequence

from opendbc.car.structs import car
from openpilot.common.hardware import ASIUS_HARDWARE, PC
from openpilot.common.params import Params
from openpilot.system.asius.registration import UNREGISTERED_DONGLE_ID
from openpilot.system.asius.vamos import webrtcd_demand_active
from openpilot.system.manager.process import ManagerProcess, NativeProcess, PythonProcess

# A Dragon runs the stock loops of modeld on the NPU and dmonitoringmodeld on the GPU
NPU_OR_MODELD = "npu" if ASIUS_HARDWARE else "modeld"

_ublox_set: str | None = None


def registered(started: bool, params: Params, CP: car.CarParams) -> bool:
  return params.get("DongleId") not in (None, UNREGISTERED_DONGLE_ID)


def offroad_camera_ready() -> bool:
  # hardwared restores these CPUs asynchronously when a headless preview starts.
  return not ASIUS_HARDWARE or {6, 7}.issubset(os.sched_getaffinity(0))

def driverview(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started or (params.get_bool("IsDriverViewEnabled") and offroad_camera_ready())

def livestream(started: bool, params: Params, CP: car.CarParams) -> bool:
  return params.get_bool("IsLiveStreaming") and (started or offroad_camera_ready())

def webrtcd_demand(started: bool, params: Params, CP: car.CarParams) -> bool:
  return webrtcd_demand_active()


def sound(started: bool, params: Params, CP: car.CarParams) -> bool:
  return driverview(started, params, CP) or params.get_bool("VoiceAlertsEnabled")

def navd(started: bool, params: Params, CP: car.CarParams) -> bool:
  # Asius v0 has no screen. navd also serves the app there, on every drive and offroad when navigation is on.
  if ASIUS_HARDWARE:
    return started or params.get_bool("NavigationEnabled")
  return started and params.get_bool("NavigationEnabled")

def storage_upload(started: bool, params: Params, CP: car.CarParams) -> bool:
  return not PC and registered(started, params, CP) and params.get_bool("StorageUploadEnabled")

def m10d(started: bool, params: Params, CP: car.CarParams) -> bool:
  global _ublox_set
  # m10d publishes gpsLocationExternal, like ubloxd on comma hardware (see ublox() in process_config.py)
  path = params.get_param_path()
  if _ublox_set != path:
    if not params.get_bool("UbloxAvailable"):
      params.put_bool("UbloxAvailable", True, block=True)
    _ublox_set = path
  return started


def _insert_after(procs: list[ManagerProcess], name: str, proc: ManagerProcess) -> None:
  idx = next((i for i, p in enumerate(procs) if p.name == name), len(procs) - 1)
  procs.insert(idx + 1, proc)


def apply_asius_procs(procs: Sequence[ManagerProcess]) -> list[ManagerProcess]:
  # process_config.py is still loading here, but everything above the hook already exists
  from openpilot.system.manager.process_config import always_run, logging, notcar, or_

  out = list(procs)
  by_name = {p.name: p for p in out}

  def python(name: str, module: str | None = None, should_run=None, enabled: bool | None = None) -> None:
    p = by_name[name]
    assert isinstance(p, PythonProcess)
    if module is not None:
      p.module = module
    if should_run is not None:
      p.should_run = should_run
    if enabled is not None:
      p.enabled = enabled

  # Asius has no comma services: athena and the comma uploader are replaced by appd and the storage uploader
  by_name["manage_athenad"].enabled = False
  by_name["uploader"].enabled = False
  _insert_after(out, "manage_athenad", PythonProcess("appd", "openpilot.system.asius.appd", registered, enabled=ASIUS_HARDWARE))
  _insert_after(out, "uploader", PythonProcess("route_summaryd", "openpilot.system.loggerd.route_summary", always_run))
  _insert_after(out, "route_summaryd", NativeProcess("storage_uploader", "openpilot/system/loggerd/storage_uploader", ["./storage_uploader"], storage_upload))

  python("webrtcd", "openpilot.system.asius.webrtcd", or_(or_(livestream, notcar), webrtcd_demand) if ASIUS_HARDWARE else always_run)
  python("soundd", "openpilot.selfdrive.v0.soundd" if ASIUS_HARDWARE else None, sound)
  python("navd", "openpilot.selfdrive.v0.navd" if ASIUS_HARDWARE else None, navd)
  python("updated", "openpilot.system.updated.manual" if ASIUS_HARDWARE else None, always_run)
  _insert_after(out, "soundd", PythonProcess("ledd", "openpilot.selfdrive.v0.ledd", always_run, enabled=ASIUS_HARDWARE))
  _insert_after(out, "pigeond", PythonProcess("m10d", "openpilot.system.ubloxd.m10d", m10d, enabled=ASIUS_HARDWARE))

  if ASIUS_HARDWARE:
    # VamOS mcud owns Panda firmware verification and flashing; launch native ./pandad directly.
    pandad_idx = next(i for i, p in enumerate(out) if p.name == "pandad")
    out[pandad_idx] = NativeProcess("pandad", "openpilot/selfdrive/pandad", ["./pandad"], always_run)
    encoderd = by_name["encoderd"]
    assert isinstance(encoderd, NativeProcess)
    encoderd.should_run = logging
    stream_encoderd = by_name["stream_encoderd"]
    assert isinstance(stream_encoderd, NativeProcess)
    stream_encoderd.should_run = or_(livestream, notcar)
    camerad = by_name["camerad"]
    assert isinstance(camerad, NativeProcess)
    camerad.should_run = or_(driverview, livestream)
    python("webcamerad", should_run=driverview)
    python("dmonitoringd", should_run=driverview)
    python("dmonitoringmodeld", "openpilot.selfdrive.v0.dmonitoringmodeld", driverview)
    python("modeld", f"openpilot.selfdrive.{NPU_OR_MODELD}.modeld")
    python("micd", "openpilot.selfdrive.v0.micd")
    python("sensord", "openpilot.selfdrive.v0.sensord")
    python("mapsd", "openpilot.selfdrive.v0.mapsd")
    python("ui", enabled=False)

  fake_dir = os.getenv("ASIUS_FAKE_PACKAGE_DIR", "/data/fake_dragon")
  if (os.getenv("FAKE_HARDWARE") == "1" or os.path.exists(os.getenv("ASIUS_FAKE_FLAG", "/data/fake_hardware"))) and os.path.isdir(fake_dir):
    parent = os.path.dirname(os.path.abspath(fake_dir))
    if parent not in sys.path:
      sys.path.append(parent)
    out = importlib.import_module(f"{os.path.basename(os.path.abspath(fake_dir))}.state").apply_fake_procs(out)
  return out
