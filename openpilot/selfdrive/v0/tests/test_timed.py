import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.v0.timed import valid_gps_time


class FakeSubMaster:
  def __init__(self, timestamp: float, *, updated: bool = True, has_fix: bool = True, age: float = 0):
    self.updated = {"gps": updated}
    self.logMonoTime = {"gps": int((100 - age) * 1e9)}
    self.messages = {"gps": SimpleNamespace(unixTimestampMillis=timestamp, hasFix=has_fix)}

  def __getitem__(self, service: str):
    return self.messages[service]


class TestTimedGpsTimestamp(unittest.TestCase):
  @patch("openpilot.selfdrive.v0.timed.time.monotonic", return_value=100)
  def test_malformed_gps_timestamps_are_ignored(self, _monotonic):
    for timestamp in (float("nan"), float("inf"), -1, 1e300):
      with self.subTest(timestamp=timestamp):
        self.assertIsNone(valid_gps_time(FakeSubMaster(timestamp), "gps"))

  @patch("openpilot.selfdrive.v0.timed.time.monotonic", return_value=100)
  def test_requires_fresh_updated_fix(self, _monotonic):
    self.assertIsNone(valid_gps_time(FakeSubMaster(1_800_000_000_000, updated=False), "gps"))
    self.assertIsNone(valid_gps_time(FakeSubMaster(1_800_000_000_000, age=2.1), "gps"))
    self.assertIsNone(valid_gps_time(FakeSubMaster(1_800_000_000_000, has_fix=False), "gps"))


if __name__ == "__main__":
  unittest.main()
