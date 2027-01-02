import unittest
from unittest.mock import patch

from openpilot.selfdrive.v0.timed import build_clocks_msg


class TestTimedV0(unittest.TestCase):
  @patch("openpilot.selfdrive.v0.timed.system_time_valid", return_value=True)
  @patch("openpilot.selfdrive.v0.timed.time.time_ns", return_value=1_800_000_000_000_000_000)
  def test_build_clocks_msg_valid(self, _time_ns, _valid):
    msg = build_clocks_msg()
    self.assertTrue(msg.valid)
    self.assertEqual(msg.clocks.wallTimeNanos, 1_800_000_000_000_000_000)

  @patch("openpilot.selfdrive.v0.timed.system_time_valid", return_value=False)
  def test_build_clocks_msg_invalid(self, _valid):
    msg = build_clocks_msg()
    self.assertFalse(msg.valid)


if __name__ == "__main__":
  unittest.main()
