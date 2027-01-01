import unittest

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.system.asius.methods import _saved_calibration
from openpilot.system.fake.state import sync_calibration_params


class TestFakeCalibration(unittest.TestCase):
  def test_sync_calibration_params_round_trips_saved_calibration(self):
    with OpenpilotPrefix():
      sync_calibration_params("calibrated", 100.0, 1.22)
      saved = _saved_calibration(Params())
      self.assertIsNotNone(saved)
      assert saved is not None
      self.assertEqual(saved["calStatus"], "calibrated")
      self.assertEqual(saved["calPerc"], 100)
      self.assertEqual(len(saved["rpyCalib"]), 3)
      self.assertAlmostEqual(saved["height"][0], 1.22, places=4)

      sync_calibration_params("uncalibrated", 42.4, 1.35)
      updated = _saved_calibration(Params())
      self.assertIsNotNone(updated)
      assert updated is not None
      self.assertEqual(updated["calStatus"], "uncalibrated")
      self.assertEqual(updated["calPerc"], 42)
      self.assertAlmostEqual(updated["height"][0], 1.35, places=4)


if __name__ == "__main__":
  unittest.main()
