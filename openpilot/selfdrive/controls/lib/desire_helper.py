import math

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

# Blinker-driven turn and keep constants (from plan-long-cool-desires)
TURN_ARM_SPEED = 40 * CV.MPH_TO_MS
TURN_POSSIBLE = 0.2          # model's turn prediction for the blinker side, any horizon, last 2 s
TURN_LIKELY = 0.7            # pulse even when the plan does not speed up, below TURN_LIKELY_SPEED
TURN_LIKELY_SPEED = 25 * CV.MPH_TO_MS
TURN_PULL_AWAY_ACCEL = 0.2   # m/s^2, car starts to move out of a stop
TURN_PLAN_SPEEDUP = 0.3      # m/s the plan gains in 2 s
TURN_POSSIBLE_DECAY = 0.5    # 1/s, holds prediction peak for 2 s
TURN_STOPPED_SPEED = 0.3     # m/s
TURN_ENGAGED_IN_TURN_ANGLE = 20.0  # deg of steering wheel
TURN_ENGAGE_WAIT = 0.5       # s after engaging before a pulse
TURN_ROLLING_SPEED = 2.0     # m/s, below this the car is at a stop or rolling stop
TURN_REARM_SPEED = 2.0       # m/s
TURN_REARM_STOP_TIME = 0.5   # s below TURN_REARM_SPEED before re-arming
TURN_REARM_MIN_TIME = 5.0    # s since last pulse
KEEP_PRED_THRESHOLD = 0.5    # blinker keep prediction threshold
TURN_RESET_TIME = 1.0        # s without blinker before resetting fired flags
TURN_BLINKER_HOLD = 3.0      # s the blinker direction stays held after cancel

# Navigation-driven turn and keep constants (tuned on Impala big model footage)
NAV_TURN_ARM_DIST = 110.0    # m, show nav turn armed alert within this distance
NAV_TURN_ARM_TTC = 7.5       # s, show nav turn armed alert within this time-to-maneuver
NAV_TURN_FIRE_DIST_MAX = 95.0
NAV_TURN_FIRE_DIST_MIN = 3.0
NAV_TURN_FIRE_TTC = 4.5      # s before maneuver: Impala needs 2.5-4.5 s to bend plan & brake smoothly
NAV_TURN_CLOSE_DIST = 22.0   # m: fire even if slow (when moving >= TURN_ROLLING_SPEED)
NAV_TURN_STOP_DIST = 35.0    # m: max distance to fire a pull-away turn pulse from a stop
NAV_TURN_SPEED_MAX = 22.0    # m/s (~50 mph)
NAV_TURN_MIN_ANGLE = 35.0    # deg: below this, treat as keep or ignore
NAV_KEEP_MIN_ANGLE = 15.0    # deg: minimum angle for slight turns
NAV_OFF_RAMP_TURN_ANGLE = 55.0
NAV_TURN_OVERRIDE_PRED = 0.35  # allow firing near corner even if an unmapped/close side street is flagged
NAV_TURN_REARM_MIN_TIME = 4.5  # s: re-pulse if Impala's 6.6 s desire window expired while stopped/crawling
NAV_TURN_MAX_PULSES = 2
NAV_TURN_MAX_STOP_PULSES = 3   # allow a 3rd pull-away pulse for multi-car red-light turn queues
NAV_GPS_MAX_ACCURACY_M = 25.0  # above this GPS error, require model turn prediction before firing

NAV_KEEP_ARM_DIST = 180.0
NAV_KEEP_FIRE_DIST_MAX = 160.0
NAV_KEEP_FIRE_DIST_MIN = 5.0
NAV_KEEP_FIRE_TTC = 5.0
NAV_KEEP_CLOSE_DIST = 45.0
NAV_KEEP_EDGE_BYPASS_DIST = 25.0  # within 25 m, allow keep even if curb/edge is still tight
NAV_KEEP_BSM_SPEED_MIN = 5.0      # m/s: enforce blindspot check on keep/turn-lane entry above this speed
NAV_KEEP_PRED_DIST = 120.0
NAV_KEEP_PRED_THRESHOLD = 0.20
NAV_LANE_KEEP_DIST_MIN = 45.0
NAV_LANE_KEEP_DIST_MAX = 140.0

ROAD_EDGE_STD_MAX = 1.5
ROAD_EDGE_INNER_PROB_MIN = 0.20
ROAD_EDGE_OUTER_PROB_CLEAR = 0.35
ROAD_EDGE_MIN_GAP_M = 1.8

# Auto-blinker lead distances / TTC (gated by AutoBlinkers param on supported cars)
NAV_AUTO_BLINKER_TTC = 5.5
NAV_AUTO_BLINKER_TURN_DIST = 65.0
NAV_AUTO_BLINKER_TURN_CLOSE_DIST = 30.0
NAV_AUTO_BLINKER_KEEP_DIST = 90.0
NAV_AUTO_BLINKER_KEEP_CLOSE_DIST = 45.0


def road_edge_clearance(model_v2) -> tuple[bool, bool]:
  """Return (left_clear, right_clear): False only when a confident road edge hugs our lane with no adjacent lane."""
  try:
    lines = model_v2.laneLines
    line_probs = model_v2.laneLineProbs
    edges = model_v2.roadEdges
    edge_stds = model_v2.roadEdgeStds
    if len(lines) < 4 or len(line_probs) < 4 or len(edges) < 2 or len(edge_stds) < 2:
      return True, True
  except AttributeError:
    return True, True

  out = [True, True]
  for side, (edge_idx, inner_idx, outer_idx) in enumerate(((0, 1, 0), (1, 2, 3))):
    edge_std = float(edge_stds[edge_idx])
    inner_prob = float(line_probs[inner_idx])
    outer_prob = float(line_probs[outer_idx])
    if not (math.isfinite(edge_std) and math.isfinite(inner_prob) and math.isfinite(outer_prob)):
      continue
    if edge_std > ROAD_EDGE_STD_MAX or inner_prob < ROAD_EDGE_INNER_PROB_MIN or outer_prob >= ROAD_EDGE_OUTER_PROB_CLEAR:
      continue
    ex, ey = edges[edge_idx].x, edges[edge_idx].y
    iy = lines[inner_idx].y
    n = min(len(ex), len(ey), len(iy))
    gaps = [abs(float(ey[k]) - float(iy[k])) for k in range(n)
            if 5.0 <= float(ex[k]) <= 40.0 and math.isfinite(float(ey[k])) and math.isfinite(float(iy[k]))]
    if gaps and max(gaps) < ROAD_EDGE_MIN_GAP_M:
      out[side] = False
  return out[0], out[1]


def classify_nav_maneuver(nav_instruction) -> tuple[str, int]:
  """Classify a NavInstruction into ('turn' | 'keep' | 'none', LaneChangeDirection)."""
  if nav_instruction is None:
    return 'none', LaneChangeDirection.none

  m_type = (getattr(nav_instruction, 'maneuverType', '') or '').lower()
  m_mod = (getattr(nav_instruction, 'maneuverModifier', '') or '').lower()
  angle = float(getattr(nav_instruction, 'maneuverAngle', 0.0) or 0.0)
  exit_num = int(getattr(nav_instruction, 'maneuverExit', 0) or 0)
  if not math.isfinite(angle):
    angle = 0.0

  if 'left' in m_mod:
    direction = LaneChangeDirection.left
  elif 'right' in m_mod:
    direction = LaneChangeDirection.right
  else:
    direction = LaneChangeDirection.none

  if direction == LaneChangeDirection.none or m_type in ('depart', 'arrive', 'new name', '') or m_mod in ('straight', 'uturn'):
    return 'none', LaneChangeDirection.none

  if m_type in ('roundabout', 'rotary', 'roundabout turn'):
    # Never pulse turnRight on generic roundabout entry; only keepRight for immediate 1st exit right
    if exit_num == 1 and m_mod in ('right', 'slight right'):
      return 'keep', LaneChangeDirection.right
    return 'none', LaneChangeDirection.none

  if m_type in ('exit roundabout', 'exit rotary'):
    return 'keep', direction

  if m_type in ('fork', 'merge', 'on ramp'):
    return 'keep', direction

  if m_type == 'off ramp':
    if abs(angle) >= NAV_OFF_RAMP_TURN_ANGLE:
      return 'turn', direction
    return 'keep', direction

  if m_type in ('turn', 'end of road', 'continue', 'use lane'):
    if m_mod in ('slight left', 'slight right'):
      if angle == 0.0 or abs(angle) >= NAV_KEEP_MIN_ANGLE:
        return 'keep', direction
      return 'none', LaneChangeDirection.none
    if m_mod in ('left', 'right', 'sharp left', 'sharp right'):
      if angle != 0.0:
        if abs(angle) < NAV_KEEP_MIN_ANGLE:
          return 'none', LaneChangeDirection.none
        if abs(angle) < NAV_TURN_MIN_ANGLE:
          return 'keep', direction
        # Require turn angle sign to agree with modifier
        if (direction == LaneChangeDirection.right and angle < 0) or (direction == LaneChangeDirection.left and angle > 0):
          return 'none', LaneChangeDirection.none
      return 'turn', direction

  return 'none', LaneChangeDirection.none


def nav_lane_keep_side(nav_instruction, turn_dir: int) -> bool:
  """True when Mapbox lane guidance shows active lanes exclusively on turn_dir's side of the road."""
  lanes = getattr(nav_instruction, 'lanes', None)
  if not lanes or len(lanes) < 2 or turn_dir == LaneChangeDirection.none:
    return False
  active = [bool(lane.active) for lane in lanes]
  if not any(active) or all(active):
    return False
  if turn_dir == LaneChangeDirection.left:
    return active[0] and not active[-1]
  if turn_dir == LaneChangeDirection.right:
    return active[-1] and not active[0]
  return False


class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.desire = log.Desire.none

    # Blinker turn / keep state
    self.turn_armed = LaneChangeDirection.none
    self.turn_fired = False
    self.turn_possible = 0.0
    self.prev_plan_speedup = True
    self.turn_moved = False
    self.turn_blinker = LaneChangeDirection.none
    self.turn_blinker_timer = 0.0
    self.keep_fired = False
    self.turn_since_pulse = 0.0
    self.prev_cruise = None
    self.turn_engage_timer = 0.0
    self.turn_stop_timer = 0.0
    self.turn_off_timer = 0.0
    self.turn_direction = LaneChangeDirection.none
    self.turn_timer = 0.0
    # Per-side taint latch (iqpilot): blinkers started above TURN_ARM_SPEED or during hazards never arm a turn
    self.blinker_tainted = {LaneChangeDirection.left: False, LaneChangeDirection.right: False}

    # Navigation turn / keep state
    self.nav_desire = log.Desire.none
    self.nav_maneuver_id = 0
    self.nav_turn_pulses = 0
    self.nav_keep_fired = False
    self.nav_canceled = False
    self.nav_moved_since_pulse = False
    self.nav_since_pulse = 0.0
    self.nav_turn_active = False
    self.auto_blinker_direction = LaneChangeDirection.none

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def _reset_nav_maneuver(self, maneuver_id: int) -> None:
    self.nav_maneuver_id = maneuver_id
    self.nav_turn_pulses = 0
    self.nav_keep_fired = False
    self.nav_canceled = False
    self.nav_moved_since_pulse = False
    self.nav_since_pulse = 999.0

  def update(self, carstate, lateral_active, lane_change_prob,
             turn_prob=0.0, turn_pred=(0.0, 0.0), plan_speedup=0.0, keep_pred=(0.0, 0.0),
             nav_instruction=None, nav_desires_enabled=False, road_edge_clear=(True, True)):
    v_ego = carstate.vEgo
    hazards = carstate.leftBlinker and carstate.rightBlinker
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # Per-side blinker taint latch: high-speed lane-change blinkers and hazards never convert into turns when slowing
    taint_now = hazards or v_ego >= TURN_ARM_SPEED
    self.blinker_tainted[LaneChangeDirection.left] = bool(carstate.leftBlinker) and (
      self.blinker_tainted[LaneChangeDirection.left] or taint_now)
    self.blinker_tainted[LaneChangeDirection.right] = bool(carstate.rightBlinker) and (
      self.blinker_tainted[LaneChangeDirection.right] or taint_now)

    # Track maneuver identity early so approaching nav turns can suppress spurious preLaneChange (StarPilot)
    nav_id = int(getattr(nav_instruction, 'maneuverId', 0) or 0) if (nav_desires_enabled and nav_instruction is not None) else 0
    if nav_id != self.nav_maneuver_id:
      self._reset_nav_maneuver(nav_id)

    suppress_pre_lc = False
    if nav_desires_enabled and nav_instruction is not None and not self.nav_canceled and one_blinker and v_ego < TURN_ARM_SPEED:
      nk_pre, nd_pre = classify_nav_maneuver(nav_instruction)
      d_pre = float(getattr(nav_instruction, 'maneuverDistance', float('nan')))
      if nk_pre == 'turn' and nd_pre == self.get_lane_change_direction(carstate) and math.isfinite(d_pre):
        ttc_pre = d_pre / max(v_ego, 3.5)
        if -4.0 <= d_pre <= NAV_TURN_FIRE_DIST_MAX and ttc_pre <= 6.5:
          suppress_pre_lc = True

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      if suppress_pre_lc and self.lane_change_state == LaneChangeState.preLaneChange:
        self.lane_change_state = LaneChangeState.off
        self.lane_change_direction = LaneChangeDirection.none
        self.lane_change_timer = 0.0
      if (self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and
          not below_lane_change_speed and not suppress_pre_lc):
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif torque_applied and not blindspot_detected:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    # Common stop, engage, and speedup tracking
    self.turn_stop_timer = self.turn_stop_timer + DT_MDL if v_ego < TURN_REARM_SPEED else 0.0
    self.turn_since_pulse += DT_MDL
    self.nav_since_pulse += DT_MDL
    speeding_up = plan_speedup > TURN_PLAN_SPEEDUP
    speedup_edge = speeding_up and not self.prev_plan_speedup
    self.prev_plan_speedup = speeding_up

    # Track cruise engage transition to avoid pulsing mid-turn
    cruise_enabled = bool(carstate.cruiseState.enabled)
    just_engaged = cruise_enabled and self.prev_cruise is False
    if just_engaged:
      self.turn_engage_timer = 0.0
    self.turn_engage_timer += DT_MDL
    self.prev_cruise = cruise_enabled

    # Blinker hold (only for untainted single-side turn blinkers)
    if one_blinker:
      blinker = self.get_lane_change_direction(carstate)
      if self.blinker_tainted[blinker]:
        self.turn_blinker = LaneChangeDirection.none
      else:
        if blinker != self.turn_blinker:
          self.turn_fired = False
          self.keep_fired = False
        self.turn_blinker = blinker
        self.turn_blinker_timer = 0.0
    else:
      if hazards:
        self.turn_blinker = LaneChangeDirection.none
      else:
        self.turn_blinker_timer += DT_MDL
        if self.turn_blinker_timer > TURN_BLINKER_HOLD:
          self.turn_blinker = LaneChangeDirection.none

    blinker_on = self.turn_blinker != LaneChangeDirection.none
    side_pred = turn_pred[0] if self.turn_blinker == LaneChangeDirection.left else turn_pred[1]
    self.turn_possible = max(side_pred, self.turn_possible - TURN_POSSIBLE_DECAY * DT_MDL)
    turn_allowed = blinker_on and cruise_enabled

    if just_engaged and abs(carstate.steeringAngleDeg) > TURN_ENGAGED_IN_TURN_ANGLE:
      if blinker_on:
        self.turn_fired = True
        self.turn_moved = False
      if nav_id != 0:
        self.nav_canceled = True

    # Only the blinker going off resets blinker turn/keep state
    self.turn_off_timer = 0.0 if one_blinker else self.turn_off_timer + DT_MDL
    if self.turn_off_timer > TURN_RESET_TIME:
      self.turn_fired = False
      self.keep_fired = False

    lane_changing = self.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing)
    if not turn_allowed:
      self.turn_armed = LaneChangeDirection.none
    else:
      self.turn_moved = self.turn_moved or v_ego > TURN_ROLLING_SPEED
      if self.turn_fired and self.turn_moved and self.turn_stop_timer > TURN_REARM_STOP_TIME and \
         self.turn_direction == LaneChangeDirection.none and self.turn_since_pulse > TURN_REARM_MIN_TIME:
        self.turn_fired = False
      if v_ego < TURN_ARM_SPEED and not self.turn_fired and self.turn_direction == LaneChangeDirection.none and not lane_changing:
        self.turn_armed = self.turn_blinker
      else:
        self.turn_armed = LaneChangeDirection.none

    # Active turn lasts until the model's turn desire prob falls
    if self.turn_direction != LaneChangeDirection.none:
      self.turn_timer += DT_MDL
      if not lateral_active or self.turn_timer > LANE_CHANGE_TIME_MAX or (turn_prob < 0.02 and self.turn_timer >= LANE_CHANGE_START_TIME):
        self.turn_direction = LaneChangeDirection.none
        self.nav_turn_active = False

    self.desire = log.Desire.none
    self.nav_desire = log.Desire.none
    self.auto_blinker_direction = LaneChangeDirection.none

    # 1. Blinker-triggered turns (highest priority over navigation)
    at_stop = v_ego < TURN_ROLLING_SPEED
    rolling_stop = at_stop and v_ego > TURN_STOPPED_SPEED and speeding_up
    pull_away = at_stop and speeding_up and (carstate.aEgo > TURN_PULL_AWAY_ACCEL or rolling_stop)
    rolling = not at_stop and speedup_edge and self.turn_possible > TURN_POSSIBLE
    likely = not at_stop and v_ego < TURN_LIKELY_SPEED and self.turn_possible > TURN_LIKELY
    if self.turn_armed != LaneChangeDirection.none and self.turn_engage_timer > TURN_ENGAGE_WAIT and (pull_away or rolling or likely):
      self.desire = log.Desire.turnLeft if self.turn_armed == LaneChangeDirection.left else log.Desire.turnRight
      self.turn_direction = self.turn_armed
      self.nav_turn_active = False
      self.turn_timer = 0.0
      self.turn_armed = LaneChangeDirection.none
      self.turn_fired = True
      self.turn_moved = False
      self.turn_since_pulse = 0.0
      # Suppress duplicate nav turn for the same intersection
      if nav_id != 0:
        self.nav_turn_pulses = NAV_TURN_MAX_PULSES
      return

    # 2. Blinker-triggered keep left/right
    keep_side_pred = keep_pred[0] if self.turn_blinker == LaneChangeDirection.left else keep_pred[1]
    if turn_allowed and not self.keep_fired and not lane_changing and self.turn_direction == LaneChangeDirection.none and \
       keep_side_pred > KEEP_PRED_THRESHOLD:
      self.desire = log.Desire.keepLeft if self.turn_blinker == LaneChangeDirection.left else log.Desire.keepRight
      self.keep_fired = True
      return

    # 3. Standard blinker lane change
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = log.Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = log.Desire.laneChangeRight
      return

    # 4. Navigation-driven turns and keeps (when no blinker or lane change is active)
    if not (nav_desires_enabled and cruise_enabled and lateral_active and not blinker_on and not one_blinker and not hazards and not lane_changing):
      self.nav_turn_active = False
      return

    # Keep auto-blinker active through an in-progress nav turn even if navd already stepped past the intersection
    if self.nav_turn_active and self.turn_direction != LaneChangeDirection.none:
      opposing_turn_steer = self.steering_pressed and (
        (self.turn_direction == LaneChangeDirection.right and carstate.steeringTorque > 0) or
        (self.turn_direction == LaneChangeDirection.left and carstate.steeringTorque < 0))
      if opposing_turn_steer:
        self.nav_canceled = True
        self.nav_turn_active = False
        return
      self.auto_blinker_direction = self.turn_direction

    if nav_instruction is None or self.nav_canceled:
      return

    nav_kind, nav_dir = classify_nav_maneuver(nav_instruction)
    if nav_kind == 'none' or nav_dir == LaneChangeDirection.none:
      return

    # Driver pressing wheel opposite to nav cancels this maneuver
    opposing_steer = self.steering_pressed and (
      (nav_dir == LaneChangeDirection.right and carstate.steeringTorque > 0) or
      (nav_dir == LaneChangeDirection.left and carstate.steeringTorque < 0))
    if opposing_steer:
      self.nav_canceled = True
      self.nav_turn_active = False
      self.auto_blinker_direction = LaneChangeDirection.none
      return

    d = float(nav_instruction.maneuverDistance)
    if not math.isfinite(d):
      return
    ttc = d / max(v_ego, 3.5)
    clear_to_maneuver = bool(getattr(nav_instruction, 'clearToManeuver', True))
    gps_acc = float(getattr(nav_instruction, 'gpsAccuracy', 0.0) or 0.0)
    gps_accurate = not math.isfinite(gps_acc) or gps_acc <= NAV_GPS_MAX_ACCURACY_M
    nav_tp = turn_pred[0] if nav_dir == LaneChangeDirection.left else turn_pred[1]
    nav_kp = keep_pred[0] if nav_dir == LaneChangeDirection.left else keep_pred[1]
    edge_clear = bool(road_edge_clear[0] if nav_dir == LaneChangeDirection.left else road_edge_clear[1])
    side_bsm = bool(carstate.leftBlindspot if nav_dir == LaneChangeDirection.left else carstate.rightBlindspot)
    keep_bsm_ok = not (side_bsm and v_ego >= NAV_KEEP_BSM_SPEED_MIN)

    if self.nav_turn_pulses > 0:
      self.nav_moved_since_pulse = self.nav_moved_since_pulse or v_ego > TURN_ROLLING_SPEED

    if nav_kind == 'turn':
      # Show nav turn armed status when approaching
      if -5.0 <= d <= NAV_TURN_ARM_DIST and ttc <= NAV_TURN_ARM_TTC:
        self.nav_desire = log.Desire.turnLeft if nav_dir == LaneChangeDirection.left else log.Desire.turnRight
      if -4.0 <= d <= NAV_AUTO_BLINKER_TURN_DIST and ttc <= NAV_AUTO_BLINKER_TTC and \
         (clear_to_maneuver or d <= NAV_AUTO_BLINKER_TURN_CLOSE_DIST):
        self.auto_blinker_direction = nav_dir

      # Optional early keep pulse into an opening turn-only lane indicated by Mapbox lanes (guarded by road edge + BSM)
      if not self.nav_keep_fired and self.nav_turn_pulses == 0 and self.turn_direction == LaneChangeDirection.none and \
         self.turn_engage_timer > TURN_ENGAGE_WAIT and NAV_LANE_KEEP_DIST_MIN <= d <= NAV_LANE_KEEP_DIST_MAX and \
         edge_clear and keep_bsm_ok and nav_lane_keep_side(nav_instruction, nav_dir) and nav_kp > NAV_KEEP_PRED_THRESHOLD:
        self.desire = log.Desire.keepLeft if nav_dir == LaneChangeDirection.left else log.Desire.keepRight
        self.nav_keep_fired = True
        return

      # Decide if a fresh turn pulse is allowed (initial pulse, expired buffer decay up to 2, or stop-queue pull-away up to 3)
      can_fire_first = self.nav_turn_pulses == 0
      stopped_rearm = (0 < self.nav_turn_pulses < NAV_TURN_MAX_STOP_PULSES and
                       self.turn_stop_timer > TURN_REARM_STOP_TIME and self.nav_since_pulse >= NAV_TURN_REARM_MIN_TIME)
      expired_rearm = (0 < self.nav_turn_pulses < NAV_TURN_MAX_PULSES and self.nav_since_pulse >= NAV_TURN_REARM_MIN_TIME and
                       turn_prob < 0.05 and d <= NAV_TURN_STOP_DIST and
                       (ttc <= NAV_TURN_FIRE_TTC or d <= NAV_TURN_CLOSE_DIST))
      can_fire_turn = can_fire_first or stopped_rearm or expired_rearm

      if can_fire_turn and self.turn_direction == LaneChangeDirection.none and self.turn_engage_timer > TURN_ENGAGE_WAIT and \
         v_ego < NAV_TURN_SPEED_MAX and NAV_TURN_FIRE_DIST_MIN <= d <= NAV_TURN_FIRE_DIST_MAX:
        clear_ok = clear_to_maneuver or d <= NAV_TURN_CLOSE_DIST or nav_tp > NAV_TURN_OVERRIDE_PRED
        gps_ok = gps_accurate or nav_tp > 0.5
        moving_trigger = (not at_stop) and gps_ok and (ttc <= NAV_TURN_FIRE_TTC or d <= NAV_TURN_CLOSE_DIST)
        stop_trigger = at_stop and gps_ok and d <= NAV_TURN_STOP_DIST and (pull_away or (v_ego > TURN_STOPPED_SPEED and nav_tp > 0.5))
        if clear_ok and (moving_trigger or stop_trigger):
          self.desire = log.Desire.turnLeft if nav_dir == LaneChangeDirection.left else log.Desire.turnRight
          self.turn_direction = nav_dir
          self.nav_turn_active = True
          self.auto_blinker_direction = nav_dir
          self.turn_timer = 0.0
          self.nav_turn_pulses += 1
          self.nav_moved_since_pulse = False
          self.nav_since_pulse = 0.0
          return

    elif nav_kind == 'keep':
      if -5.0 <= d <= NAV_KEEP_ARM_DIST and ttc <= NAV_TURN_ARM_TTC:
        self.nav_desire = log.Desire.keepLeft if nav_dir == LaneChangeDirection.left else log.Desire.keepRight
      if -4.0 <= d <= NAV_AUTO_BLINKER_KEEP_DIST and ttc <= NAV_AUTO_BLINKER_TTC and \
         (clear_to_maneuver or d <= NAV_AUTO_BLINKER_KEEP_CLOSE_DIST):
        self.auto_blinker_direction = nav_dir

      if not self.nav_keep_fired and self.turn_direction == LaneChangeDirection.none and \
         self.turn_engage_timer > TURN_ENGAGE_WAIT and NAV_KEEP_FIRE_DIST_MIN <= d <= NAV_KEEP_FIRE_DIST_MAX and \
         keep_bsm_ok and (edge_clear or d <= NAV_KEEP_EDGE_BYPASS_DIST):
        clear_ok = clear_to_maneuver or d <= NAV_KEEP_CLOSE_DIST or nav_kp > NAV_KEEP_PRED_THRESHOLD
        gps_ok = gps_accurate or nav_kp > NAV_KEEP_PRED_THRESHOLD
        trigger = (ttc <= NAV_KEEP_FIRE_TTC or d <= NAV_KEEP_CLOSE_DIST or
                   (d <= NAV_KEEP_PRED_DIST and nav_kp > NAV_KEEP_PRED_THRESHOLD))
        if clear_ok and gps_ok and trigger:
          self.desire = log.Desire.keepLeft if nav_dir == LaneChangeDirection.left else log.Desire.keepRight
          self.nav_keep_fired = True
          return
