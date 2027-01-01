"""Shared JSON state and event log helpers for fake hardware services."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

FLAG_FILE = Path(os.environ.get("ASIUS_FAKE_FLAG", "/data/fake_hardware"))
STATE_DIR = Path(os.environ.get("ASIUS_FAKE_DIR", "/tmp/asius-fake"))
STATE_FILE = STATE_DIR / "state.json"
LED_STATE_FILE = STATE_DIR / "leds.json"
LED_LOG_FILE = STATE_DIR / "leds.jsonl"
SPEAKER_STATE_FILE = STATE_DIR / "speaker.json"
SPEAKER_LOG_FILE = STATE_DIR / "speaker.jsonl"
VIDEO_SYNC_FILE = STATE_DIR / "video_sync"

DEFAULT_STATE: dict[str, Any] = {
  "panda": {
    "connected": True,
    "type": "cuatro",
    "ignition_line": False,
    "ignition_can": False,
    "controls_allowed": False,
    "safety_model": "tesla",
    "voltage_mv": 12600,
    "current_ma": 420,
    "fan_power": 0,
    "heartbeat_lost": False,
    "fault_status": "none",
  },
  "car": {
    "fingerprint": "TESLA_MODEL_3",
    "brand": "tesla",
    "not_car": False,
    "speed_kph": 0.0,
    "cruise_kph": 80.0,
    "gear": "park",
    "can_valid": True,
    "gas_pressed": False,
    "brake_pressed": False,
    "steering_pressed": False,
    "steering_torque": 0.0,
    "left_blinker": False,
    "right_blinker": False,
    "door_open": False,
    "seatbelt_unlatched": False,
    "standstill": True,
  },
  "selfdrive": {
    "enabled": False,
    "active": False,
    "engageable": True,
    "experimental_mode": False,
    "state": "disabled",
    "alert_text1": "",
    "alert_text2": "",
    "alert_status": "normal",
    "alert_size": "none",
    "alert_type": "",
    "alert_sound": "none",
    "sound_seq": 0,
    "sound_until": 0.0,
    "events": [],
  },
  "driver": {
    "face_detected": True,
    "awareness_percent": 100,
    "distracted": False,
    "rhd": False,
    "alert_level": "none",
    "lockout": False,
    "pitch": 0.0,
    "yaw": 0.0,
  },
  "calibration": {
    "status": "calibrated",
    "percent": 100.0,
    "height": 1.22,
  },
  "gps": {
    "mode": "track",
    "connected": True,
    "has_fix": True,
    "lat": 58.3641446,
    "lon": 26.7405041,
    "alt": 45.0,
    "speed_kph": None,
    "bearing": 173.0,
    "accuracy": 1.05,
    "auto_move": False,
  },
  "camera": {
    "enabled": True,
    "mode": "video",
    "brightness": 120,
    "dropped": [],
  },
  "mic": {
    "db": 40.0,
  },
  "sensors": {
    "enabled": True,
    "accel_z": 9.81,
    "temp_c": 35.0,
  },
}


def ensure_dir() -> None:
  STATE_DIR.mkdir(parents=True, exist_ok=True)
  try:
    # Non-sticky 0o777 so both the openpilot user (program/stack) and vamos can atomically os.replace state.json.
    os.chmod(STATE_DIR, 0o777)
  except OSError:
    pass


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
  for key, value in patch.items():
    if isinstance(value, dict) and isinstance(base.get(key), dict):
      _deep_merge(base[key], value)
    else:
      base[key] = value
  return base


def _atomic_write_json(path: Path, data: Any) -> None:
  ensure_dir()
  tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
  tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
  try:
    os.chmod(tmp, 0o666)
  except OSError:
    pass
  os.replace(tmp, path)


def load_state() -> dict[str, Any]:
  state = copy.deepcopy(DEFAULT_STATE)
  try:
    raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
      _deep_merge(state, raw)
  except (OSError, ValueError):
    pass
  return state


def save_state(state: dict[str, Any]) -> dict[str, Any]:
  _atomic_write_json(STATE_FILE, state)
  return state


def update_state(patch: dict[str, Any]) -> dict[str, Any]:
  state = load_state()
  _deep_merge(state, patch)
  return save_state(state)


def reset_state() -> dict[str, Any]:
  return save_state(copy.deepcopy(DEFAULT_STATE))


def wall_time() -> float:
  return time.time()  # noqa: TID251


def write_snapshot(path: Path, data: dict[str, Any]) -> None:
  _atomic_write_json(path, data)


def append_event(path: Path, event: dict[str, Any], max_lines: int = 500) -> None:
  ensure_dir()
  record = {"t": round(wall_time(), 3), **event}
  line = json.dumps(record, separators=(",", ":")) + "\n"
  try:
    if not path.exists():
      path.write_text(line, encoding="utf-8")
      os.chmod(path, 0o666)
      return
    with path.open("a", encoding="utf-8") as f:
      f.write(line)
    if path.stat().st_size > max_lines * 256:
      lines = path.read_text(encoding="utf-8").splitlines()[-max_lines:]
      tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
      tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
      try:
        os.chmod(tmp, 0o666)
      except OSError:
        pass
      os.replace(tmp, path)
  except OSError:
    pass


def read_tail(path: Path, count: int = 20) -> list[dict[str, Any]]:
  try:
    lines = path.read_text(encoding="utf-8").splitlines()[-count:]
    return [json.loads(line) for line in lines if line.strip()]
  except (OSError, ValueError):
    return []


class StateWatcher:
  """Caches state.json and reloads only when mtime_ns changes."""

  def __init__(self) -> None:
    self._mtime: int | None = None
    self._state: dict[str, Any] = load_state()
    self._next_check = 0.0

  def get(self, now: float | None = None, interval: float = 0.05) -> dict[str, Any]:
    t = time.monotonic() if now is None else now
    if t < self._next_check:
      return self._state
    self._next_check = t + interval
    try:
      mtime = STATE_FILE.stat().st_mtime_ns
    except OSError:
      mtime = None
    if mtime != self._mtime:
      self._mtime = mtime
      self._state = load_state()
    return self._state


def sync_car_params(fingerprint: str, brand: str | None = None, not_car: bool = False) -> None:
  """Write CarParams/CarParamsPersistent/CarParamsCache so the app displays the fake car."""
  from opendbc.car.structs import car
  from openpilot.common.params import Params

  cp = car.CarParams.new_message()
  cp.carFingerprint = fingerprint
  cp.brand = brand or (fingerprint.split("_", 1)[0].lower() if fingerprint else "mock")
  cp.notCar = not_car
  cp.maxLateralAccel = 3.0
  raw = cp.to_bytes()
  params = Params()
  params.put("CarParams", raw)
  params.put("CarParamsPersistent", raw)
  params.put("CarParamsCache", raw)


def sync_calibration_params(status: str, percent: float, height: float = 1.22) -> None:
  """Write CalibrationParams so parked liveState displays the fake calibration."""
  from openpilot.cereal import messaging
  from openpilot.common.params import Params

  em = messaging.new_message("extrinsicsCalibration", valid=True)
  em.extrinsicsCalibration.calStatus = status
  em.extrinsicsCalibration.calPerc = max(0, min(100, int(round(float(percent)))))
  em.extrinsicsCalibration.height = [float(height)]
  em.extrinsicsCalibration.rpyCalib = [0.0, 0.0, 0.0]
  em.extrinsicsCalibration.wideFromDeviceEuler = [0.0, 0.0, 0.0]
  Params().put("CalibrationParams", em.to_bytes())


def apply_fake_procs(procs: list) -> list:
  """Rewrite process_config.procs for FAKE_HARDWARE without cluttering upstream rows."""
  from openpilot.common.hardware import ASIUS_HARDWARE, PC
  from openpilot.system.manager.process import PythonProcess
  from openpilot.system.asius.procs import driverview, livestream, m10d
  from openpilot.system.manager.process_config import always_run, only_onroad, or_

  disabled = {
    "webcamerad", "micd", "mapsd", "calibrationd", "torqued", "controlsd", "joystickd",
    "selfdrived", "card", "qcomgpsd", "ubloxd", "pigeond", "plannerd", "maneuversd",
    "lateral_maneuversd", "radard",
  }
  replacements = {
    "camerad": PythonProcess("camerad", "openpilot.system.fake.fake_cameras", or_(driverview, livestream)),
    "sensord": PythonProcess("sensord", "openpilot.system.fake.fake_sensors", only_onroad, enabled=not PC),
    "soundd": PythonProcess("soundd", "openpilot.system.fake.fake_speakers", always_run),
    "ledd": PythonProcess("ledd", "openpilot.system.fake.fake_leds", always_run, enabled=ASIUS_HARDWARE),
    "pandad": PythonProcess("pandad", "openpilot.system.fake.fake_panda", always_run),
    "m10d": PythonProcess("m10d", "openpilot.system.fake.fake_gps", m10d, enabled=ASIUS_HARDWARE),
  }
  out = []
  for p in procs:
    if p.name in replacements:
      out.append(replacements[p.name])
    else:
      if p.name in disabled:
        p.enabled = False
      out.append(p)
  out.append(PythonProcess("fake_car", "openpilot.system.fake.fake_car", or_(only_onroad, driverview), enabled=True))
  return out
