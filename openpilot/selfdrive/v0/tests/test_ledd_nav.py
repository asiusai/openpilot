import unittest
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.selfdrive.v0.ledd import GREEN, NavLedFocus, nav_focus_channels

LEFT, RIGHT, NONE = log.LaneChangeDirection.left, log.LaneChangeDirection.right, log.LaneChangeDirection.none


class FakeSm(dict):
  def __init__(self, distance=None, v_ego=10.0, turn=NONE, maneuver=('turn', 'left', -90.0)):
    super().__init__()
    nav = distance is not None
    self.seen = {'modelV2': True, 'navInstruction': nav, 'carState': True}
    self.alive = dict(self.seen)
    self.valid = dict(self.seen)
    self['modelV2'] = SimpleNamespace(meta=SimpleNamespace(turnDirection=turn))
    self['carState'] = SimpleNamespace(vEgo=v_ego)
    kind, modifier, angle = maneuver
    self['navInstruction'] = SimpleNamespace(maneuverId=1, maneuverDistance=distance if nav else 0., maneuverType=kind,
                                             maneuverModifier=modifier, maneuverAngle=angle, maneuverExit=0, lanes=[])


def run(focus, sm, seconds, start=0.0):
  t = start
  side, width = focus.update(sm, t)
  while t < start + seconds:
    t += 0.05
    side, width = focus.update(sm, t)
  return side, width, t


class TestNavLedFocus(unittest.TestCase):
  def test_far_turn_keeps_all_leds(self):
    side, width, _ = run(NavLedFocus(), FakeSm(distance=300.0), 2.0)
    self.assertEqual((side, width), (NONE, 8.0))

  def test_narrows_with_closeness_then_widens_after_turn(self):
    focus = NavLedFocus()
    # 10 m/s, 60 m: 6 s to the turn -> part way
    side, width, t = run(focus, FakeSm(distance=60.0), 2.0)
    self.assertEqual(side, LEFT)
    self.assertTrue(2.0 < width < 8.0)
    # In the turn: the two leftmost LEDs
    side, width, t = run(focus, FakeSm(distance=5.0, turn=LEFT), 2.0, t)
    self.assertEqual((side, width), (LEFT, 2.0))
    # After the turn: widens slowly, not at once
    side, width, t = run(focus, FakeSm(distance=400.0, maneuver=('turn', 'right', 90.0)), 1.0, t)
    self.assertTrue(2.0 < width < 8.0)
    side, width, t = run(focus, FakeSm(distance=400.0), 3.0, t)
    self.assertEqual((side, width), (NONE, 8.0))

  def test_keep_narrows_less(self):
    _, width, _ = run(NavLedFocus(), FakeSm(distance=5.0, maneuver=('fork', 'slight right', 14.0)), 3.0)
    self.assertEqual(width, 4.0)

  def test_side_change_widens_first(self):
    focus = NavLedFocus()
    _, _, t = run(focus, FakeSm(distance=5.0, turn=LEFT), 2.0)
    side, width = focus.update(FakeSm(distance=5.0, turn=RIGHT), t + 0.05)
    self.assertEqual(side, LEFT)
    self.assertGreater(width, 2.0)

  def test_channels(self):
    # From the driver's seat, LED 8 is on the left
    left = nav_focus_channels(GREEN, 100, LEFT, 2.5)
    self.assertEqual([round(rgb[1]) for rgb in left], [0, 0, 0, 0, 0, 50, 100, 100])
    right = nav_focus_channels(GREEN, 100, RIGHT, 2.0)
    self.assertEqual([round(rgb[1]) for rgb in right], [100, 100, 0, 0, 0, 0, 0, 0])
    self.assertEqual(nav_focus_channels(GREEN, 100, NONE, 2.0), [[0, 100, 0]] * 8)


if __name__ == '__main__':
  unittest.main()
