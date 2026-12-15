"""Ignition state for safety checks of app input (remote joystick). Device permissions belong to the VamOS agent."""
import threading
import time

from openpilot.cereal import log, messaging

_lock = threading.Lock()
_state = None


def _boottime_ns() -> int:
  return time.clock_gettime_ns(time.CLOCK_BOOTTIME) if hasattr(time, 'CLOCK_BOOTTIME') else time.monotonic_ns()


def ignition_state() -> bool | None:
  """Unknown/stale Panda state must not grant ignition-off privileges."""
  global _state
  with _lock:
    first = _state is None
    if first:
      # RPCs and live snapshots poll at varying rates; freshness comes from message time.
      _state = messaging.SubMaster(['pandaStates'], ignore_avg_freq=['pandaStates'])
    _state.update(200 if first else 0)
    age = (_boottime_ns() - _state.logMonoTime['pandaStates']) / 1e9
    if not _state.all_checks(['pandaStates']) or not 0 <= age < 1:
      return None
    pandas = [p for p in _state['pandaStates'] if p.pandaType != log.PandaState.PandaType.unknown]
    return any(p.ignitionLine or p.ignitionCan for p in pandas) if pandas else None
