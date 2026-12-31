import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from openpilot.selfdrive.v0.navd import AsiusRouteEngine

METER = 1.0 / 111194.92664455873


class FakeParams:
  def __init__(self):
    self._data = {"NavigationEnabled": True}

  def get(self, key):
    return self._data.get(key)

  def get_bool(self, key):
    return bool(self._data.get(key, False))

  def put(self, key, val):
    self._data[key] = val

  def remove(self, key):
    self._data.pop(key, None)

  def get_param_path(self):
    return "/nonexistent-fake-params"


class FakeStore:
  def position(self):
    return None

  def save_position(self, pos):
    pass

  def publish(self, *args, **kwargs):
    return True


class TestAsiusNavd(unittest.TestCase):
  def test_geometry_distance_and_turn_transition(self):
    m = METER
    steps: list[dict[str, Any]] = [
      {'geometry': {'coordinates': [[0, 0], [0, 100 * m], [0, 150 * m]]}, 'distance': 190.0, 'duration': 15.0,
       'bannerInstructions': [{'distanceAlongGeometry': 150, 'primary': {'text': 'East St', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0, 150 * m], [100 * m, 150 * m]]}, 'distance': 100.0, 'duration': 10.0,
       'maneuver': {'type': 'turn', 'modifier': 'right'}},
    ]
    sm = MagicMock()
    pm = MagicMock()
    params = FakeParams()
    engine = AsiusRouteEngine(sm, pm, params=params, store=FakeStore())
    engine.started = True
    engine.last_known = False
    engine.last_position, engine.last_bearing = (0, 0), 0
    geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in steps]
    engine.nav_destination = (100 * m, 150 * m)
    engine.set_route(steps, geometry, 0)

    def last_msg():
      return pm.send.call_args.args[1]

    engine.last_position = (3 * m, 70 * m)
    engine.send_instruction()
    self.assertAlmostEqual(last_msg().navInstruction.maneuverDistance, 80.0, delta=0.5)

    engine.last_position = (0, 150 * m)
    engine.send_instruction()
    self.assertAlmostEqual(last_msg().navInstruction.maneuverDistance, 0.0, delta=0.5)
    self.assertEqual(engine.step_idx, 0)

    engine.last_position = (15 * m, 150 * m)
    self.assertFalse(engine.should_recompute())
    engine.send_instruction()
    self.assertEqual(engine.step_idx, 1)

    engine.step_idx = 0
    engine.last_position = (0, 155 * m)
    engine.send_instruction()
    self.assertAlmostEqual(last_msg().navInstruction.maneuverDistance, -5.0, delta=0.5)


class TestCalibrationdV0(unittest.TestCase):
  def test_v0_limits(self):
    import importlib
    import openpilot.selfdrive.locationd.calibrationd as cal
    try:
      with patch.object(cal.HARDWARE, 'get_device_type', return_value='v0'):
        importlib.reload(cal)
        np.testing.assert_allclose(cal.PITCH_LIMITS, np.radians([-10.0, 15.0]))
        np.testing.assert_allclose(cal.YAW_LIMITS, np.radians([-12.0, 12.0]))
    finally:
      importlib.reload(cal)
