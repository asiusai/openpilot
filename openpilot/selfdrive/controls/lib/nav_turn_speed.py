import numpy as np

from openpilot.common.realtime import DT_MDL

TURN_ENTRY_BUFFER = 8.0   # m before maneuver node where turn speed should be reached
TURN_RELEASE_DIST = -4.0  # m past maneuver node where turn speed hold ends
MAX_LOOKAHEAD_DIST = 300.0
ACTUATOR_LEAD_S = 0.4

COAST_START_DECEL = 0.45  # m/s^2 required decel to start tapering throttle
BRAKE_START_DECEL = 0.85  # m/s^2 required decel to reach zero throttle and begin braking
BRAKE_FULL_DECEL = 1.25   # m/s^2 required decel where full kinematic decel tracks 1:1
NAV_DECEL_MIN = -2.2      # m/s^2 max braking from map turn slowdown
HOLD_KP = 0.9             # 1/s proportional speed-cap gain through turn entry
HOLD_MAX_DECEL = -2.0     # m/s^2 max braking in hold zone

NAV_JERK_DOWN = 1.5       # m/s^3 comfortable braking ramp-in
NAV_JERK_UP = 2.0         # m/s^3 smooth braking release


class NavTurnSpeedController:
  """Computes a smooth, jerk-limited pre-turn deceleration cap from navInstruction geometry."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.a_nav = 0.0
    self.active = False
    self.target_speed = 0.0

  def reset(self, a_init: float = 0.0) -> None:
    self.a_nav = float(a_init)
    self.active = False
    self.target_speed = 0.0

  def _release(self, a_reference: float) -> tuple[float | None, bool, float]:
    """Smoothly ramp braking back up to a_reference at NAV_JERK_UP before deactivating."""
    if not self.active:
      self.a_nav = float(a_reference)
      self.target_speed = 0.0
      return None, False, 0.0
    next_a = self.a_nav + NAV_JERK_UP * self.dt
    if next_a >= a_reference:
      self.active = False
      self.target_speed = 0.0
      self.a_nav = float(a_reference)
      return None, False, 0.0
    self.a_nav = float(next_a)
    return self.a_nav, False, self.target_speed

  def update(self, v_ego: float, a_reference: float, nav_valid: bool,
             maneuver_distance: float, maneuver_speed: float) -> tuple[float | None, bool, float]:
    """Return (a_target_nav or None, slowing_flag, target_turn_speed_ms)."""
    if not nav_valid or maneuver_speed <= 0.5 or not np.isfinite(maneuver_distance) or not np.isfinite(maneuver_speed):
      return self._release(a_reference)

    if maneuver_distance > MAX_LOOKAHEAD_DIST or maneuver_distance < TURN_RELEASE_DIST:
      return self._release(a_reference)

    v_turn = float(maneuver_speed)
    if v_ego <= v_turn - 0.5:
      return self._release(a_reference)

    if maneuver_distance <= TURN_ENTRY_BUFFER:
      # Through the turn entry: proportional speed cap so car glides cleanly at v_turn without lurching
      raw_target = float(np.clip((v_turn - v_ego) * HOLD_KP, HOLD_MAX_DECEL, 0.25))
      if raw_target >= a_reference and v_ego <= v_turn:
        return self._release(a_reference)
      slowing = raw_target < a_reference - 0.05
    else:
      d_brake = max(maneuver_distance - TURN_ENTRY_BUFFER - v_ego * ACTUATOR_LEAD_S, 1.0)
      req_decel = max(0.0, (v_ego ** 2 - v_turn ** 2) / (2.0 * d_brake))
      # Smoothly blend with proportional speed cap as v_ego nears v_turn so deceleration eases off naturally
      a_cap = float(np.clip((v_turn - v_ego) * HOLD_KP, HOLD_MAX_DECEL, 0.25))
      if req_decel <= COAST_START_DECEL:
        if not self.active:
          return self._release(a_reference)
        # Keep gentle speed cap if still close to turn entry, otherwise release smoothly
        if maneuver_distance > TURN_ENTRY_BUFFER + 12.0 or v_ego <= v_turn:
          return self._release(a_reference)
        raw_target = min(a_reference, a_cap)
        slowing = raw_target < a_reference - 0.05
      elif req_decel <= BRAKE_START_DECEL:
        coast_frac = float(np.interp(req_decel, [COAST_START_DECEL, BRAKE_START_DECEL], [1.0, 0.0]))
        raw_target = max(a_reference, 0.0) * coast_frac + min(a_reference, 0.0)
        slowing = a_reference > raw_target + 0.05
      else:
        brake = float(np.interp(req_decel, [BRAKE_START_DECEL, BRAKE_FULL_DECEL], [0.0, -BRAKE_FULL_DECEL]))
        if req_decel > BRAKE_FULL_DECEL:
          brake = max(-req_decel, NAV_DECEL_MIN)
        # Never brake harder than needed to reach v_turn smoothly (prevents overshoot & exit jerk)
        brake = max(brake, a_cap)
        raw_target = min(a_reference, brake)
        slowing = True

    if not self.active:
      self.a_nav = float(a_reference)
    self.a_nav = float(np.clip(raw_target, self.a_nav - NAV_JERK_DOWN * self.dt, self.a_nav + NAV_JERK_UP * self.dt))
    self.active = True
    self.target_speed = v_turn
    return self.a_nav, slowing, v_turn
