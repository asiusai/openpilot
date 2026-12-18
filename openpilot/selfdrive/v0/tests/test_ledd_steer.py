import unittest
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.selfdrive.v0.ledd import GREEN, LED_OWN_ALERTS, RED, SteerIndicator, engaged_warning, steer_channels


class FakeLateral:
  def __init__(self, which):
    self._which = which

  def which(self):
    return self._which


class FakeSm(dict):
  def __init__(self, curvature=0.0, desired=None, v_ego=15.0, lat_active=True, alert_type='', alert_sound='none'):
    super().__init__()
    services = ('controlsState', 'carState', 'carControl', 'vehicleParameters', 'selfdriveState', 'carOutput')
    self.seen = dict.fromkeys(services, True)
    self.alive = dict.fromkeys(services, True)
    self.valid = dict.fromkeys(services, True)
    self['controlsState'] = SimpleNamespace(lateralControlState=FakeLateral('angleState'), curvature=curvature,
                                            desiredCurvature=curvature if desired is None else desired)
    self['carState'] = SimpleNamespace(vEgo=v_ego)
    self['carControl'] = SimpleNamespace(latActive=lat_active)
    self['vehicleParameters'] = SimpleNamespace(roll=0.0)
    self['selfdriveState'] = SimpleNamespace(active=True, state=log.SelfdriveState.OpenpilotState.enabled, alertType=alert_type,
                                             alertSound=alert_sound, alertStatus=log.SelfdriveState.AlertStatus.normal)


def green_levels(channels):
  return [round(rgb[1] / 100, 2) for rgb in channels]


class TestSteerIndicator(unittest.TestCase):
  def settle(self, sm, steps=40):
    indicator = SteerIndicator()
    for _ in range(steps):
      use = indicator.update(sm)
    return use

  def test_straight_is_all_green(self):
    use = self.settle(FakeSm(curvature=0.0))
    self.assertEqual(steer_channels(use, False, 100), [[0.0, 100.0, 0.0]] * 8)

  def test_left_turn_shrinks_left_and_turns_yellow(self):
    # 1.5 m/s^2 of 3.0: half the steering use, toward LED 8 (the driver's left)
    use = self.settle(FakeSm(curvature=1.5 / 15.0 ** 2))
    self.assertAlmostEqual(use, 0.5, places=2)
    levels = [max(rgb) for rgb in steer_channels(use, False, 100)]
    self.assertEqual(levels[7], 100.0)
    self.assertEqual(levels[0], 0.0)
    self.assertGreater(sum(1 for level in levels if level > 0), 3)
    # Green, then yellow at 75 %, then red at full use on LEDs 7-8 only
    self.assertEqual(steer_channels(0.4, False, 100)[7], [0.0, 100.0, 0.0])
    yellow = steer_channels(0.75, False, 100)[7]
    self.assertGreater(yellow[0], 0.0)
    self.assertGreater(yellow[1], 0.0)
    full = steer_channels(1.0, False, 100)
    self.assertEqual(full[6:], [[100.0, 0.0, 0.0]] * 2)
    self.assertTrue(all(max(rgb) == 0.0 for rgb in full[:6]))

  def test_right_turn_uses_the_right_end(self):
    use = self.settle(FakeSm(curvature=-3.0 / 15.0 ** 2))
    channels = steer_channels(use, False, 100)
    self.assertEqual([round(max(rgb), 2) for rgb in channels], [100.0, 100.0] + [0.0] * 6)

  def test_saturated_is_red_on_the_turn_side(self):
    channels = steer_channels(-1.0, True, 100)
    self.assertEqual(channels[:2], [[100.0, 0.0, 0.0]] * 2)
    self.assertEqual(max(channels[2]), 0.0)
    self.assertEqual((RED.green, RED.blue), (0, 0))

  def test_not_steering_is_zero(self):
    self.assertEqual(self.settle(FakeSm(curvature=0.02, lat_active=False)), 0.0)

  def test_responds_within_a_few_frames(self):
    indicator = SteerIndicator()
    sm = FakeSm(curvature=3.0 / 15.0 ** 2)
    uses = [indicator.update(sm) for _ in range(6)]  # 0.3 s at 20 Hz
    self.assertGreater(uses[-1], 0.9)

  def test_own_alerts_do_not_blink_all_leds(self):
    for alert in LED_OWN_ALERTS:
      sm = FakeSm(alert_type=f'{alert}/warning', alert_sound='promptRepeat')
      self.assertIsNone(engaged_warning(sm))
    self.assertEqual(engaged_warning(FakeSm(alert_type='fcw/warning', alert_sound='warningImmediateSystem')), RED)
    self.assertEqual(GREEN.green, 180)


if __name__ == '__main__':
  unittest.main()
