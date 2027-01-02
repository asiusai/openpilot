"""Asius changes to the manager process list. process_config.py calls apply_asius_procs() on the stock list."""
import os
from collections.abc import Sequence

from opendbc.car.structs import car
from openpilot.common.hardware import ASIUS_HARDWARE, PC
from openpilot.common.params import Params
from openpilot.system.asius.registration import UNREGISTERED_DONGLE_ID
from openpilot.system.manager.process import ManagerProcess, NativeProcess, PythonProcess

FAKE = os.getenv("FAKE_HARDWARE") == "1" or os.path.exists(os.getenv("ASIUS_FAKE_FLAG", "/data/fake_hardware"))
# A Dragon runs the stock loops of modeld and dmonitoringmodeld with its models on the NPU
NPU_OR_MODELD = "npu" if ASIUS_HARDWARE else "modeld"

_param_cache_dir_key: tuple[str, int, int] | None = None
_bool_cache: dict[str, bool] = {}
_value_cache: dict[str, object] = {}
_ublox_set: str | None = None


def _sync_param_cache(params: Params) -> bool:
  global _param_cache_dir_key
  try:
    path = params.get_param_path()
    st = os.stat(path)
  except (AttributeError, OSError, TypeError):
    return False
  key = (path, st.st_ino, st.st_mtime_ns)
  if key != _param_cache_dir_key:
    _bool_cache.clear()
    _value_cache.clear()
    _param_cache_dir_key = key
  return True


def _get_bool(params: Params, key: str) -> bool:
  if not _sync_param_cache(params):
    return params.get_bool(key)
  val = _bool_cache.get(key)
  if val is None:
    val = params.get_bool(key)
    _bool_cache[key] = val
  return val


def _get_param(params: Params, key: str):
  if not _sync_param_cache(params):
    return params.get(key)
  if key not in _value_cache:
    _value_cache[key] = params.get(key)
  return _value_cache[key]


def registered(started: bool, params: Params, CP: car.CarParams) -> bool:
  return _get_param(params, "DongleId") not in (None, UNREGISTERED_DONGLE_ID)


def offroad_camera_ready() -> bool:
  # hardwared restores these CPUs asynchronously when a headless preview starts.
  return not ASIUS_HARDWARE or {6, 7}.issubset(os.sched_getaffinity(0))

def driverview(started: bool, params: Params, CP: car.CarParams) -> bool:
  return started or (_get_bool(params, "IsDriverViewEnabled") and offroad_camera_ready())

def livestream(started: bool, params: Params, CP: car.CarParams) -> bool:
  return _get_bool(params, "IsLiveStreaming") and (started or offroad_camera_ready())

def sound(started: bool, params: Params, CP: car.CarParams) -> bool:
  return driverview(started, params, CP) or _get_bool(params, "VoiceAlertsEnabled")


def webrtcd_demand(started: bool, params: Params, CP: car.CarParams) -> bool:
  from openpilot.system.asius.webrtcd import webrtcd_demand_active
  return webrtcd_demand_active()

def navd(started: bool, params: Params, CP: car.CarParams) -> bool:
  # Asius v0 has no screen. navd also serves the app there, on every drive and offroad when navigation is on.
  if ASIUS_HARDWARE:
    return started or _get_bool(params, "NavigationEnabled")
  return started and _get_bool(params, "NavigationEnabled")

def storage_upload(started: bool, params: Params, CP: car.CarParams) -> bool:
  return not PC and registered(started, params, CP) and _get_bool(params, "StorageUploadEnabled")

def m10d(started: bool, params: Params, CP: car.CarParams) -> bool:
  global _ublox_set
  # m10d publishes gpsLocationExternal, like ubloxd on comma hardware (see ublox() in process_config.py)
  path = params.get_param_path()
  if _ublox_set != path:
    if not _get_bool(params, "UbloxAvailable"):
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
  _insert_after(out, "route_summaryd", PythonProcess("storage_uploader", "openpilot.system.loggerd.storage_uploader", storage_upload))

  # webrtcd starts on demand on Asius hardware (prepareLive/startStream/livestream/notcar) to save offroad RAM.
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
    python("dmonitoringmodeld", f"openpilot.selfdrive.{NPU_OR_MODELD}.dmonitoringmodeld", driverview)
    python("modeld", f"openpilot.selfdrive.{NPU_OR_MODELD}.modeld")
    python("timed", "openpilot.selfdrive.v0.timed")
    python("micd", "openpilot.selfdrive.v0.micd")
    python("sensord", "openpilot.selfdrive.v0.sensord")
    python("mapsd", "openpilot.selfdrive.v0.mapsd")
    python("ui", enabled=False)

  if FAKE:
    from openpilot.system.fake.state import apply_fake_procs
    out = apply_fake_procs(out)
  return out
