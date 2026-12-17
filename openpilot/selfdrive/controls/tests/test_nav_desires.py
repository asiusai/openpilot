import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.desire_helper import (
  DesireHelper,
  LaneChangeDirection,
  classify_nav_maneuver,
  nav_lane_keep_side,
)
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan_horizon, get_lane_center_curvature
from openpilot.selfdrive.controls.lib.nav_turn_speed import NavTurnSpeedController
from openpilot.selfdrive.modeld.constants import ModelConstants


def make_cs(**overrides):
  base = {
    'vEgo': 8.0,
    'aEgo': 0.0,
    'steeringAngleDeg': 0.0,
    'steeringPressed': False,
    'steeringTorque': 0.0,
    'leftBlinker': False,
    'rightBlinker': False,
    'leftBlindspot': False,
    'rightBlindspot': False,
    'cruiseState': SimpleNamespace(enabled=True),
  }
  base.update(overrides)
  return SimpleNamespace(**base)


def make_nav(**overrides):
  base = {
    'maneuverId': 1,
    'maneuverDistance': 30.0,
    'maneuverType': 'turn',
    'maneuverModifier': 'right',
    'maneuverAngle': 90.0,
    'maneuverSpeed': 4.8,
    'maneuverExit': 0,
    'clearToManeuver': True,
    'lanes': [],
  }
  base.update(overrides)
  return SimpleNamespace(**base)


class TestNavDesires(unittest.TestCase):
  def test_classify_nav_maneuver(self):
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='turn', maneuverModifier='right', maneuverAngle=85.0)),
                     ('turn', LaneChangeDirection.right))
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='end of road', maneuverModifier='left', maneuverAngle=-80.0)),
                     ('turn', LaneChangeDirection.left))
    # Rejects straight-road turn label with tiny geometry angle
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='turn', maneuverModifier='left', maneuverAngle=-4.0)),
                     ('none', LaneChangeDirection.none))
    # Moderate bend becomes keep, not sharp turn
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='turn', maneuverModifier='left', maneuverAngle=-25.0)),
                     ('keep', LaneChangeDirection.left))
    # Forks, merges, off-ramps
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='fork', maneuverModifier='slight right', maneuverAngle=14.0)),
                     ('keep', LaneChangeDirection.right))
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='off ramp', maneuverModifier='right', maneuverAngle=65.0)),
                     ('turn', LaneChangeDirection.right))
    # Roundabouts: ignore generic / 2nd-exit entry; keepRight only on 1st exit right or exit roundabout
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='roundabout', maneuverModifier='right', maneuverExit=2, maneuverAngle=45.0)),
                     ('none', LaneChangeDirection.none))
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='roundabout', maneuverModifier='right', maneuverExit=1, maneuverAngle=45.0)),
                     ('keep', LaneChangeDirection.right))
    self.assertEqual(classify_nav_maneuver(make_nav(maneuverType='exit roundabout', maneuverModifier='right', maneuverAngle=45.0)),
                     ('keep', LaneChangeDirection.right))
    # Straight / arrive / uturn ignored
    for mt, mm in (('new name', 'straight'), ('arrive', 'right'), ('continue', 'uturn')):
      self.assertEqual(classify_nav_maneuver(make_nav(maneuverType=mt, maneuverModifier=mm, maneuverAngle=90.0)),
                       ('none', LaneChangeDirection.none))

  def test_nav_turn_timing_intervening_and_single_pulse(self):
    dh = DesireHelper()
    cs = make_cs(vEgo=8.0)
    # Warm up engage timer (> 0.5 s)
    for _ in range(15):
      dh.update(cs, True, 0.0, nav_instruction=make_nav(maneuverDistance=140.0), nav_desires_enabled=True)
      self.assertEqual(dh.desire, log.Desire.none)

    # At 34 m (TTC = 4.25 s <= 4.5 s), blocked while clearToManeuver is False
    dh.update(cs, True, 0.0, nav_instruction=make_nav(maneuverDistance=34.0, clearToManeuver=False), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.none)
    self.assertEqual(dh.nav_desire, log.Desire.turnRight)

    # Once past the earlier side street, fires exactly one turnRight pulse
    dh.update(cs, True, 0.0, nav_instruction=make_nav(maneuverDistance=32.0, clearToManeuver=True), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.turnRight)
    self.assertEqual(dh.turn_direction, LaneChangeDirection.right)

    # Next frame returns to none and does not double-fire
    dh.update(cs, True, 0.0, turn_prob=0.9, nav_instruction=make_nav(maneuverDistance=30.0), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.none)

  def test_nav_turn_rearms_after_red_light_stop(self):
    dh = DesireHelper()
    for _ in range(15):
      dh.update(make_cs(vEgo=8.0), True, 0.0, nav_instruction=make_nav(maneuverDistance=100.0), nav_desires_enabled=True)
    # First pulse approaching intersection
    dh.update(make_cs(vEgo=8.0), True, 0.0, nav_instruction=make_nav(maneuverDistance=32.0), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.turnRight)

    # Car stops at red light for 6 s (turn_prob decays, impulse falls out of 6.6 s model memory)
    for _ in range(120):
      dh.update(make_cs(vEgo=0.0, aEgo=0.0), True, 0.0, turn_prob=0.0, plan_speedup=0.0,
                nav_instruction=make_nav(maneuverDistance=18.0), nav_desires_enabled=True)
      self.assertEqual(dh.desire, log.Desire.none)

    # Light turns green: car pulls away -> fires 2nd pulse
    dh.update(make_cs(vEgo=0.6, aEgo=0.5), True, 0.0, turn_prob=0.0, plan_speedup=1.2,
              nav_instruction=make_nav(maneuverDistance=17.5), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.turnRight)

    # Multi-car red-light turn queue: 2nd full stop + pull-away fires 3rd pulse, then capped at 3
    for _ in range(120):
      dh.update(make_cs(vEgo=0.0), True, 0.0, turn_prob=0.0, nav_instruction=make_nav(maneuverDistance=15.0), nav_desires_enabled=True)
    dh.update(make_cs(vEgo=0.6, aEgo=0.5), True, 0.0, turn_prob=0.0, plan_speedup=1.2,
              nav_instruction=make_nav(maneuverDistance=14.0), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.turnRight)

    for _ in range(120):
      dh.update(make_cs(vEgo=0.0), True, 0.0, turn_prob=0.0, nav_instruction=make_nav(maneuverDistance=10.0), nav_desires_enabled=True)
    dh.update(make_cs(vEgo=0.6, aEgo=0.5), True, 0.0, turn_prob=0.0, plan_speedup=1.2,
              nav_instruction=make_nav(maneuverDistance=9.5), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.none)

  def test_blinker_and_steering_override_nav(self):
    dh = DesireHelper()
    for _ in range(15):
      dh.update(make_cs(vEgo=8.0), True, 0.0, nav_instruction=make_nav(maneuverDistance=100.0), nav_desires_enabled=True)

    # Opposite driver steering press cancels nav maneuver
    dh.update(make_cs(vEgo=8.0, steeringPressed=True, steeringTorque=1.5), True, 0.0,
              nav_instruction=make_nav(maneuverDistance=30.0, maneuverModifier='right'), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.none)
    # Even after releasing wheel, canceled maneuver stays canceled
    dh.update(make_cs(vEgo=8.0), True, 0.0,
              nav_instruction=make_nav(maneuverDistance=25.0, maneuverModifier='right'), nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.none)

    # New maneuverId allows firing again, unless physical blinker is on
    dh.update(make_cs(vEgo=8.0, leftBlinker=True), True, 0.0,
              nav_instruction=make_nav(maneuverId=2, maneuverDistance=28.0, maneuverModifier='right'), nav_desires_enabled=True)
    self.assertNotEqual(dh.desire, log.Desire.turnRight)

  def test_lane_guidance_pre_keep(self):
    lanes = [SimpleNamespace(active=False), SimpleNamespace(active=True)]
    nav = make_nav(maneuverDistance=80.0, maneuverModifier='right', lanes=lanes)
    self.assertTrue(nav_lane_keep_side(nav, LaneChangeDirection.right))
    self.assertFalse(nav_lane_keep_side(nav, LaneChangeDirection.left))
    dh = DesireHelper()
    for _ in range(15):
      dh.update(make_cs(vEgo=12.0), True, 0.0, nav_instruction=make_nav(maneuverDistance=200.0), nav_desires_enabled=True)
    dh.update(make_cs(vEgo=12.0), True, 0.0, keep_pred=(0.0, 0.3), nav_instruction=nav, nav_desires_enabled=True)
    self.assertEqual(dh.desire, log.Desire.keepRight)

  def test_nav_turn_speed_controller(self):
    ctrl = NavTurnSpeedController(dt=0.05)
    # Far away: inactive
    a, slowing, v_t = ctrl.update(15.0, 0.5, True, 280.0, 5.0)
    self.assertIsNone(a)
    self.assertFalse(slowing)
    self.assertEqual(v_t, 0.0)

    # Approaching 90 deg turn from 20 m/s -> 5 m/s and exiting past d=-10m: smooth braking & release
    v, d, a_prev = 20.0, 160.0, 0.3
    min_a, max_jerk, v_at_entry = 0.0, 0.0, None
    for step in range(700):
      a_cmd, _, _ = ctrl.update(v, 0.3, True, d, 5.0)
      a_use = 0.3 if a_cmd is None else a_cmd
      if step > 0:
        max_jerk = max(max_jerk, abs(a_use - a_prev) / 0.05)
      min_a = min(min_a, a_use)
      a_prev = a_use
      v = max(0.0, v + a_use * 0.05)
      d -= v * 0.05
      if v_at_entry is None and d <= 8.0:
        v_at_entry = v
      if d <= -15.0:
        break
    assert v_at_entry is not None
    self.assertLess(v_at_entry, 6.0)
    self.assertGreater(v_at_entry, 4.0)
    self.assertGreaterEqual(min_a, -2.25)
    self.assertLessEqual(max_jerk, 2.05)

    # Fully released past turn
    a_past, slowing_past, _ = ctrl.update(v, 0.3, True, -20.0, 5.0)
    self.assertIsNone(a_past)
    self.assertFalse(slowing_past)

  def test_curve_speed_and_plan_horizon(self):
    cs = CurveSpeed(dt=0.05)
    t = np.array(ModelConstants.T_IDXS)
    # Straight plan -> no correction
    straight = SimpleNamespace(position=SimpleNamespace(t=t), velocity=SimpleNamespace(x=np.full_like(t, 15.0)),
                               orientationRate=SimpleNamespace(z=np.zeros_like(t)))
    self.assertAlmostEqual(cs.update(straight, 0.0, 0.5), 0.5, places=3)

    # Sharp upcoming curve -> slows down proportionally
    curved = SimpleNamespace(position=SimpleNamespace(t=t), velocity=SimpleNamespace(x=np.full_like(t, 15.0)),
                             orientationRate=SimpleNamespace(z=np.full_like(t, 0.35)))
    a_out = 0.5
    for _ in range(30):
      a_out = cs.update(curved, 0.0, 0.5)
    self.assertLess(a_out, -0.5)

    # Plan horizon slows early when planned position stops short
    x = np.minimum(15.0 * t - 1.5 * t ** 2, 35.0)
    y = np.zeros_like(t)
    v = np.maximum(15.0 - 3.0 * t, 0.0)
    a = np.full_like(t, -3.0)
    x_std = np.full_like(t, 0.5)
    a_h = get_accel_from_plan_horizon(0.4, v, a, x, y, x_std, t, 0.5)
    self.assertLess(a_h, 0.0)

  def test_blinker_taint_latch_blocks_highway_and_hazard_turns(self):
    # iqpilot: blinker activated above 40 mph or during hazards never converts into a turn on slowdown
    dh = DesireHelper()
    for _ in range(15):
      dh.update(make_cs(vEgo=20.0, leftBlinker=True), True, 0.0)
    # Slow below 20 mph while still holding that same left blinker -> must NOT arm a turn
    for _ in range(15):
      dh.update(make_cs(vEgo=6.0, leftBlinker=True), True, 0.0, turn_pred=(0.9, 0.0))
      self.assertEqual(dh.turn_armed, log.LaneChangeDirection.none)
      self.assertEqual(dh.desire, log.Desire.none)

    # Hazards transitioning to single blinker must also not arm a turn
    dh.update(make_cs(vEgo=5.0, leftBlinker=True, rightBlinker=True), True, 0.0)
    dh.update(make_cs(vEgo=5.0, leftBlinker=False, rightBlinker=True), True, 0.0, turn_pred=(0.0, 0.9))
    self.assertEqual(dh.turn_armed, log.LaneChangeDirection.none)

    # Releasing both blinkers cleanly and signaling fresh below 40 mph arms normally
    for _ in range(25):
      dh.update(make_cs(vEgo=5.0), True, 0.0)
    dh.update(make_cs(vEgo=5.0, rightBlinker=True), True, 0.0)
    self.assertEqual(dh.turn_armed, log.LaneChangeDirection.right)

  def test_approaching_nav_turn_suppresses_same_side_pre_lane_change(self):
    # StarPilot: driver signaling right at 25 mph approaching a nav right turn arms the turn, not preLaneChange
    dh = DesireHelper()
    for _ in range(15):
      dh.update(make_cs(vEgo=11.5), True, 0.0, nav_instruction=make_nav(maneuverDistance=150.0), nav_desires_enabled=True)
    nav = make_nav(maneuverDistance=60.0)
    dh.update(make_cs(vEgo=11.5, rightBlinker=True), True, 0.0, nav_instruction=nav, nav_desires_enabled=True)
    self.assertEqual(dh.lane_change_state, log.LaneChangeState.off)
    self.assertEqual(dh.turn_armed, log.LaneChangeDirection.right)

    # Signaling the OPPOSITE side still allows normal preLaneChange
    dh.update(make_cs(vEgo=11.5), True, 0.0, nav_instruction=nav, nav_desires_enabled=True)
    dh.update(make_cs(vEgo=11.5, leftBlinker=True), True, 0.0, nav_instruction=nav, nav_desires_enabled=True)
    self.assertEqual(dh.lane_change_state, log.LaneChangeState.preLaneChange)

  def test_road_edge_and_bsm_guard_nav_keep_and_gps_accuracy(self):
    from openpilot.selfdrive.controls.lib.desire_helper import road_edge_clearance

    # Tight right guardrail (1.0 m from ego right line) with no adjacent lane blocks right keep
    xs = list(np.linspace(0.0, 60.0, 33))
    model_tight = SimpleNamespace(
      laneLines=[
        SimpleNamespace(x=xs, y=[-5.0] * 33),
        SimpleNamespace(x=xs, y=[-1.8] * 33),
        SimpleNamespace(x=xs, y=[1.8] * 33),
        SimpleNamespace(x=xs, y=[5.0] * 33),
      ],
      laneLineProbs=[0.8, 0.9, 0.9, 0.05],
      roadEdges=[
        SimpleNamespace(x=xs, y=[-6.0] * 33),
        SimpleNamespace(x=xs, y=[2.8] * 33),  # 1.0 m from right lane line
      ],
      roadEdgeStds=[0.4, 0.4],
    )
    self.assertEqual(road_edge_clearance(model_tight), (True, False))

    dh = DesireHelper()
    fork = make_nav(maneuverId=7, maneuverType='off ramp', maneuverModifier='slight right',
                    maneuverAngle=25.0, maneuverDistance=60.0)
    for _ in range(15):
      dh.update(make_cs(vEgo=15.0), True, 0.0, nav_instruction=make_nav(maneuverId=7, maneuverDistance=200.0),
                nav_desires_enabled=True)
    # Blocked by tight road edge at 60 m
    dh.update(make_cs(vEgo=15.0), True, 0.0, nav_instruction=fork, nav_desires_enabled=True, road_edge_clear=(True, False))
    self.assertEqual(dh.desire, log.Desire.none)
    # Blocked by right blindspot when edge opens
    dh.update(make_cs(vEgo=15.0, rightBlindspot=True), True, 0.0, nav_instruction=fork,
              nav_desires_enabled=True, road_edge_clear=(True, True))
    self.assertEqual(dh.desire, log.Desire.none)
    # Fires once edge opens and blindspot clears
    dh.update(make_cs(vEgo=15.0), True, 0.0, nav_instruction=fork, nav_desires_enabled=True, road_edge_clear=(True, True))
    self.assertEqual(dh.desire, log.Desire.keepRight)

    # Poor GPS accuracy (> 25 m) blocks blind turn firing without vision confirmation
    dh2 = DesireHelper()
    bad_gps_turn = make_nav(maneuverId=8, maneuverDistance=25.0, gpsAccuracy=40.0)
    for _ in range(15):
      dh2.update(make_cs(vEgo=8.0), True, 0.0, nav_instruction=make_nav(maneuverId=8, maneuverDistance=120.0),
                 nav_desires_enabled=True)
    dh2.update(make_cs(vEgo=8.0), True, 0.0, turn_pred=(0.0, 0.1), nav_instruction=bad_gps_turn, nav_desires_enabled=True)
    self.assertEqual(dh2.desire, log.Desire.none)
    dh2.update(make_cs(vEgo=8.0), True, 0.0, turn_pred=(0.0, 0.7), nav_instruction=bad_gps_turn, nav_desires_enabled=True)
    self.assertEqual(dh2.desire, log.Desire.turnRight)

  def test_nav_turn_speed_chained_lookahead_and_apex_hold(self):
    # iqpilot 2nd maneuver lookahead: fast off-ramp at 40 m (14 m/s) + sharp turn at 70 m (5 m/s) slows early
    ctrl = NavTurnSpeedController(dt=0.05)
    a_single, _, _ = NavTurnSpeedController(dt=0.05).update(14.0, 0.2, True, 40.0, 14.0)
    a_chain, slowing, v_tgt = ctrl.update(14.0, 0.2, True, 40.0, 14.0, second_distance=70.0, second_speed=5.0)
    self.assertIsNone(a_single)
    self.assertIsNotNone(a_chain)
    self.assertTrue(slowing)
    self.assertAlmostEqual(v_tgt, 5.0)

    # sunnypilot/StarPilot mid-turn apex hold: after navd steps past corner, wheel turned 60 deg holds accel cap
    for _ in range(20):
      ctrl.update(6.5, 0.8, True, 5.0, 5.5)
    a_apex, _, _ = ctrl.update(6.0, 1.0, True, 200.0, 0.0, steering_angle_deg=60.0, measured_lat_accel=2.2)
    self.assertIsNotNone(a_apex)
    assert a_apex is not None
    self.assertLess(a_apex, 0.4)
    # Once steering unwinds and lat accel drops, releases smoothly
    for _ in range(30):
      a_rel, _, _ = ctrl.update(6.0, 1.0, True, 200.0, 0.0, steering_angle_deg=5.0, measured_lat_accel=0.2)
    self.assertIsNone(a_rel)


  def test_lane_center_curvature(self):
    x = np.array(ModelConstants.X_IDXS)
    v = 15.0
    curve = 0.01  # 1/m, a left curve: 2.25 m/s^2 at 15 m/s
    center = curve * x ** 2 / 2
    left, right = center + 1.8, center - 1.8
    # Plan cuts 0.3 m to the inside (left) of the left curve: nudge right, toward the center
    k = get_lane_center_curvature(v, x, center + 0.3, x, left, right, 0.9, 0.9)
    self.assertLess(k, 0.0)
    self.assertLessEqual(abs(k), 0.5 / v ** 2 + 1e-9)
    # Plan to the outside of the curve: the model moves over on purpose, no nudge
    self.assertEqual(get_lane_center_curvature(v, x, center - 0.3, x, left, right, 0.9, 0.9), 0.0)
    # Straight road: no nudge even when the plan is off center
    straight = np.zeros_like(x)
    self.assertEqual(get_lane_center_curvature(v, x, straight + 0.3, x, straight + 1.8, straight - 1.8, 0.9, 0.9), 0.0)
    # Low lane line confidence: no nudge
    self.assertEqual(get_lane_center_curvature(v, x, center + 0.3, x, left, right, 0.0, 0.9), 0.0)

if __name__ == '__main__':
  unittest.main()
