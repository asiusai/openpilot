import unittest
from types import SimpleNamespace
from typing import Any, cast

from openpilot.cereal import log
from openpilot.selfdrive.v0 import sensord


class TestSensord(unittest.TestCase):
  def test_publish_imu_sample_emits_accel_gyro_and_throttled_temp(self):
    sent: list[tuple[str, Any]] = []
    pm = cast(Any, SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg))))

    ts1 = 1_000_000_000
    payload1 = sensord._SAMPLE.pack(
      ts1,
      0.1, -0.2, 9.81,
      0.01, -0.02, 0.03,
      36.5,
      sensord.FLAG_ACCEL_VALID | sensord.FLAG_GYRO_VALID | sensord.FLAG_TEMP_VALID,
      2,
      b"\x00\x00",
    )
    last_temp = sensord.publish_imu_sample(pm, payload1, 0)
    self.assertEqual(last_temp, ts1)
    self.assertEqual([s for s, _ in sent], ["accelerometer", "gyroscope", "temperatureSensor"])
    self.assertEqual(sent[0][1].accelerometer.timestamp, ts1)
    self.assertEqual(sent[0][1].accelerometer.source, log.SensorEventData.SensorSource.lsm6ds3trc)
    self.assertAlmostEqual(sent[0][1].accelerometer.acceleration.v[2], 9.81, places=5)
    self.assertAlmostEqual(sent[1][1].gyroscope.gyroUncalibrated.v[0], 0.01, places=5)
    self.assertAlmostEqual(sent[2][1].temperatureSensor.temperature, 36.5, places=4)

    # Next sample 10 ms later suppresses temperatureSensor until 0.5 s elapses
    sent.clear()
    ts2 = ts1 + 10_000_000
    payload2 = sensord._SAMPLE.pack(
      ts2, 0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 37.0,
      sensord.FLAG_ACCEL_VALID | sensord.FLAG_TEMP_VALID,
      1,
      b"\x00\x00",
    )
    last_temp = sensord.publish_imu_sample(pm, payload2, last_temp)
    self.assertEqual(last_temp, ts1)
    self.assertEqual([s for s, _ in sent], ["accelerometer"])
    self.assertEqual(sent[0][1].accelerometer.source, log.SensorEventData.SensorSource.lsm6ds3)

    # Sample >= 0.5 s later publishes temperatureSensor again
    sent.clear()
    ts3 = ts1 + 600_000_000
    payload3 = sensord._SAMPLE.pack(
      ts3, 0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 37.25,
      sensord.FLAG_TEMP_VALID,
      2,
      b"\x00\x00",
    )
    last_temp = sensord.publish_imu_sample(pm, payload3, last_temp)
    self.assertEqual(last_temp, ts3)
    self.assertEqual([s for s, _ in sent], ["temperatureSensor"])
    self.assertAlmostEqual(sent[0][1].temperatureSensor.temperature, 37.25, places=4)


if __name__ == "__main__":
  unittest.main()
