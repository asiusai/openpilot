import numpy as np

from openpilot.common.realtime import DT_MDL

TURN_ENTRY_BUFFER = 8.0   # m minimum before maneuver node where turn speed should be reached
TURN_ENTRY_TIME_LEAD = 0.9  # s * v_turn speed-proportional lead before apex (sunnypilot TARGET_OFFSET)
TURN_RELEASE_DIST = -4.0  # m past maneuver node where map turn hold ends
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
RELEASE_DEBOUNCE_S = 0.25 # s hold before releasing after GPS/curvature flicker (StarPilot TargetFilter)

# Mid-turn apex accel hold (sunnypilot vision TURNING + StarPilot turn_scene): prevents surging mid-corner
APEX_RECENT_WINDOW_S = 3.5
APEX_ENTER_STEER_DEG = 35.0
APEX_EXIT_STEER_DEG = 25.0
APEX_ENTER_LAT_ACCEL = 1.5  # m/s^2
APEX_EXIT_LAT_ACCEL = 1.1   # m/s^2


def _eval_maneuver_accel(v_ego: float, a_reference: float, active: bool,
                         distance: float, speed: float) -> tuple[float | None, bool, float]:
  """Evaluate desired accel cap for a single (distance, target_speed) maneuver."""
  if speed <= 0.5 or not np.isfinite(distance) or not np.isfinite(speed):
    return None, False, 0.0
  if distance > MAX_LOOKAHEAD_DIST or distance < TURN_RELEASE_DIST:
    return None, False, 0.0

  v_turn = float(speed)
  if v_ego <= v_turn - 0.5:
    return None, False, 0.0

  entry_buffer = max(TURN_ENTRY_BUFFER, v_turn * TURN_ENTRY_TIME_LEAD)
  if distance <= entry_buffer:
    raw_target = float(np.clip((v_turn - v_ego) * HOLD_KP, HOLD_MAX_DECEL, 0.25))
    if raw_target >= a_reference and v_ego <= v_turn:
      return None, False, 0.0
    return raw_target, raw_target < a_reference - 0.05, v_turn

  d_brake = max(distance - entry_buffer - v_ego * ACTUATOR_LEAD_S, 1.0)
  req_decel = max(0.0, (v_ego ** 2 - v_turn ** 2) / (2.0 * d_brake))
  a_cap = float(np.clip((v_turn - v_ego) * HOLD_KP, HOLD_MAX_DECEL, 0.25))
  if req_decel <= COAST_START_DECEL:
    if not active or distance > entry_buffer + 12.0 or v_ego <= v_turn:
      return None, False, 0.0
    raw_target = min(a_reference, a_cap)
    return raw_target, raw_target < a_reference - 0.05, v_turn
  if req_decel <= BRAKE_START_DECEL:
    coast_frac = float(np.interp(req_decel, [COAST_START_DECEL, BRAKE_START_DECEL], [1.0, 0.0]))
    raw_target = max(a_reference, 0.0) * coast_frac + min(a_reference, 0.0)
    return raw_target, a_reference > raw_target + 0.05, v_turn

  brake = float(np.interp(req_decel, [BRAKE_START_DECEL, BRAKE_FULL_DECEL], [0.0, -BRAKE_FULL_DECEL]))
  if req_decel > BRAKE_FULL_DECEL:
    brake = max(-req_decel, NAV_DECEL_MIN)
  brake = max(brake, a_cap)
  return min(a_reference, brake), True, v_turn


class NavTurnSpeedController:
  """Computes a smooth, jerk-limited pre-turn deceleration cap with 2-maneuver lookahead and mid-turn apex hold."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.a_nav = 0.0
    self.active = False
    self.target_speed = 0.0
    self.release_timer = 0.0
    self.recent_turn_timer = 0.0
    self.in_apex = False

  def reset(self, a_init: float = 0.0) -> None:
    self.a_nav = float(a_init)
    self.active = False
    self.target_speed = 0.0
    self.release_timer = 0.0
    self.recent_turn_timer = 0.0
    self.in_apex = False

  def _release(self, a_reference: float, debounce: bool = False) -> tuple[float | None, bool, float]:
    """Smoothly ramp braking back up to a_reference at NAV_JERK_UP before deactivating."""
    if not self.active:
      self.a_nav = float(a_reference)
      self.target_speed = 0.0
      self.release_timer = 0.0
      return None, False, 0.0
    if debounce and self.release_timer < RELEASE_DEBOUNCE_S:
      self.release_timer += self.dt
      self.a_nav = float(min(self.a_nav, a_reference))
      return self.a_nav, False, self.target_speed
    next_a = self.a_nav + NAV_JERK_UP * self.dt
    if next_a >= a_reference:
      self.active = False
      self.target_speed = 0.0
      self.release_timer = 0.0
      self.a_nav = float(a_reference)
      return None, False, 0.0
    self.a_nav = float(next_a)
    return self.a_nav, False, self.target_speed

  def update(self, v_ego: float, a_reference: float, nav_valid: bool,
             maneuver_distance: float, maneuver_speed: float,
             second_distance: float = 0.0, second_speed: float = 0.0,
             steering_angle_deg: float = 0.0, measured_lat_accel: float = 0.0) -> tuple[float | None, bool, float]:
    """Return (a_target_nav or None, slowing_flag, target_turn_speed_ms)."""
    self.recent_turn_timer = max(0.0, self.recent_turn_timer - self.dt)

    best: tuple[float, bool, float] | None = None
    if nav_valid:
      for dist, spd in ((maneuver_distance, maneuver_speed), (second_distance, second_speed)):
        a_cand, slowing_cand, v_cand = _eval_maneuver_accel(v_ego, a_reference, self.active, dist, spd)
        if a_cand is not None and (best is None or a_cand < best[0]):
          best = (a_cand, slowing_cand, v_cand)

    if best is not None:
      raw_target, slowing, v_turn = best
      self.release_timer = 0.0
      self.recent_turn_timer = APEX_RECENT_WINDOW_S
      self.in_apex = False
    else:
      # Mid-turn apex accel hold: if nav recently slowed us for a turn and we are still cornering, cap positive accel
      steer_abs = abs(steering_angle_deg) if np.isfinite(steering_angle_deg) else 0.0
      lat_abs = abs(measured_lat_accel) if np.isfinite(measured_lat_accel) else 0.0
      if self.recent_turn_timer > 0.0 and (steer_abs >= APEX_ENTER_STEER_DEG or lat_abs >= APEX_ENTER_LAT_ACCEL):
        self.in_apex = True
      elif steer_abs < APEX_EXIT_STEER_DEG and lat_abs < APEX_EXIT_LAT_ACCEL:
        self.in_apex = False

      if self.in_apex and v_ego > 2.0:
        self.recent_turn_timer = max(self.recent_turn_timer, 0.5)
        apex_cap = float(np.interp(lat_abs, [1.5, 2.3, 3.0], [0.35, 0.0, -0.35]))
        raw_target = min(a_reference, apex_cap)
        slowing = raw_target < a_reference - 0.05
        v_turn = self.target_speed
        self.release_timer = 0.0
      else:
        past_turn = nav_valid and np.isfinite(maneuver_distance) and maneuver_distance < TURN_RELEASE_DIST
        return self._release(a_reference, debounce=nav_valid and not past_turn)

    if not self.active:
      self.a_nav = float(a_reference)
    self.a_nav = float(np.clip(raw_target, self.a_nav - NAV_JERK_DOWN * self.dt, self.a_nav + NAV_JERK_UP * self.dt))
    self.active = True
    self.target_speed = v_turn
    return self.a_nav, slowing, v_turn
