import ctypes
import struct
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from openpilot.cereal import log
from openpilot.selfdrive.v0 import sensord
from openpilot.system.sensord.sensors.i2c_sensor import Sensor


class _FakeSMBus:
  def __init__(self, fd: int = 42):
    self._fd = fd

  def close(self):
    pass


class TestSensord(unittest.TestCase):
  def test_gpio_event_fd_closes_when_irq_setup_fails(self):
    stop = threading.Event()
    with patch.object(sensord.messaging, "PubMaster"), \
         patch.object(sensord, "gpio_event_fd", return_value=123), \
         patch.object(sensord, "get_irqs_for_action", side_effect=RuntimeError("irq setup failed")), \
         patch.object(sensord.os, "close") as close:
      with self.assertRaisesRegex(RuntimeError, "irq setup failed"):
        sensord.interrupt_loop([], stop)
    close.assert_called_once_with(123)

  def test_worker_failure_signals_main_thread_to_exit(self):
    stop = threading.Event()
    errors: list[BaseException] = []

    def broken_worker() -> None:
      raise RuntimeError("sensor failed")

    with patch.object(sensord.cloudlog, "exception"):
      sensord._run_sensor_thread(broken_worker, (), stop, errors)

    self.assertTrue(stop.is_set())
    self.assertIsInstance(errors[0], RuntimeError)

  def test_last_gpio_event_timestamp_picks_newest_event(self):
    event_size = ctypes.sizeof(sensord.GPIOEventData)
    self.assertEqual(event_size, 16)
    self.assertIsNone(sensord.last_gpio_event_timestamp(b"\x00" * (event_size - 1)))

    ev1 = bytes(sensord.GPIOEventData(timestamp=1000, id=1))
    ev2 = bytes(sensord.GPIOEventData(timestamp=2000, id=2))
    ev3 = bytes(sensord.GPIOEventData(timestamp=3500, id=1))
    self.assertEqual(sensord.last_gpio_event_timestamp(ev1), 1000)
    self.assertEqual(sensord.last_gpio_event_timestamp(ev1 + ev2 + ev3), 3500)

  def test_burst_reader_layout_and_axis_rotation_match_legacy(self):
    status_byte = sensord.LSM6DS3_DRDY_XLDA | sensord.LSM6DS3_DRDY_GDA
    gx, gy, gz = -1234, 5678, -910
    ax, ay, az = 4321, -2468, 16384
    raw_burst = struct.pack("<Bxxx6h", status_byte, gx, gy, gz, ax, ay, az)
    self.assertEqual(len(raw_burst), sensord.LSM6DS3_BURST_LEN)

    ioctl_calls = []

    def fake_ioctl(fd, request, arg):
      ioctl_calls.append((fd, request, arg))
      if request == sensord.I2C_RDWR:
        self.assertEqual(arg.nmsgs, 2)
        self.assertEqual(arg.msgs[0].addr, 0x6A)
        self.assertEqual(arg.msgs[0].flags, 0)
        self.assertEqual(arg.msgs[0].len, 1)
        self.assertEqual(arg.msgs[0].buf[0], sensord.LSM6DS3_REG_STAT)
        self.assertEqual(arg.msgs[1].addr, 0x6A)
        self.assertEqual(arg.msgs[1].flags, sensord.I2C_M_RD)
        self.assertEqual(arg.msgs[1].len, 16)
        ctypes.memmove(arg.msgs[1].buf, raw_burst, len(raw_burst))
      return 0

    with patch.object(sensord.fcntl, "ioctl", side_effect=fake_ioctl):
      reader = sensord.LSM6DS3BurstReader(77, 0x6A)
      sample = reader.read()

    self.assertEqual(ioctl_calls[0], (77, sensord.I2C_SLAVE, 0x6A))
    self.assertEqual(ioctl_calls[1][0], 77)
    self.assertEqual(ioctl_calls[1][1], sensord.I2C_RDWR)
    self.assertEqual(sample, (status_byte, gx, gy, gz, ax, ay, az))

    # Compare burst event builders against V0LSM6DS3Accel.get_event and V0LSM6DS3Gyro.get_event.
    source = log.SensorEventData.SensorSource.lsm6ds3trc
    with patch("openpilot.system.sensord.sensors.i2c_sensor.SMBus", return_value=_FakeSMBus()):
      accel = sensord.V0LSM6DS3Accel(1)
      gyro = sensord.V0LSM6DS3Gyro(1)
    accel.source = source
    gyro.source = source

    accel_bytes = struct.pack("<3h", ax, ay, az)
    gyro_bytes = struct.pack("<3h", gx, gy, gz)
    with patch.object(accel, "read", side_effect=[bytes([status_byte]), accel_bytes]), \
         patch.object(gyro, "read", side_effect=[bytes([status_byte]), gyro_bytes]):
      legacy_accel = accel.get_event(999)
      legacy_gyro = gyro.get_event(999)

    fast_accel = sensord.accel_event_from_raw(999, source, ax, ay, az)
    fast_gyro = sensord.gyro_event_from_raw(999, source, gx, gy, gz)
    for fast_v, legacy_v in zip(fast_accel.acceleration.v, legacy_accel.acceleration.v, strict=True):
      self.assertAlmostEqual(fast_v, legacy_v, places=5)
    for fast_v, legacy_v in zip(fast_gyro.gyroUncalibrated.v, legacy_gyro.gyroUncalibrated.v, strict=True):
      self.assertAlmostEqual(fast_v, legacy_v, places=5)

  def test_interrupt_loop_verifies_if_inc_and_publishes_burst_with_last_ts(self):
    with patch("openpilot.system.sensord.sensors.i2c_sensor.SMBus", return_value=_FakeSMBus(fd=55)):
      accel = sensord.V0LSM6DS3Accel(1)
      gyro = sensord.V0LSM6DS3Gyro(1)
    accel.source = log.SensorEventData.SensorSource.lsm6ds3trc
    gyro.source = log.SensorEventData.SensorSource.lsm6ds3trc

    # Reject missing IF_INC bit in CTRL3_C.
    stop = threading.Event()
    with patch.object(sensord.messaging, "PubMaster"), \
         patch.object(sensord, "gpio_event_fd", return_value=123), \
         patch.object(sensord, "get_irqs_for_action", return_value=[]), \
         patch.object(sensord.os, "close") as close_mock, \
         patch.object(accel, "read", return_value=bytes([0x00])):
      with self.assertRaises(Sensor.SensorException):
        sensord.interrupt_loop([(accel, "accelerometer", True), (gyro, "gyroscope", True)], stop)
    close_mock.assert_called_once_with(123)

    # Normal burst read publishes accel only when only XLDA is ready, with newest batched timestamp.
    sent: list[tuple[str, Any]] = []
    fake_pm = SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg)))
    batched = bytes(sensord.GPIOEventData(timestamp=111, id=1)) + bytes(sensord.GPIOEventData(timestamp=222, id=1))
    raw_burst = struct.pack("<Bxxx6h", sensord.LSM6DS3_DRDY_XLDA, 10, 20, 30, 100, -200, 300)

    def fake_ioctl(fd, request, arg):
      if request == sensord.I2C_RDWR:
        ctypes.memmove(arg.msgs[1].buf, raw_burst, len(raw_burst))
      return 0

    stop = threading.Event()
    poller = MagicMock()
    def poll_once(_timeout):
      stop.set()
      return [(123, sensord.select.POLLIN)]
    poller.poll.side_effect = poll_once

    with patch.object(sensord.messaging, "PubMaster", return_value=fake_pm), \
         patch.object(sensord, "gpio_event_fd", return_value=123), \
         patch.object(sensord, "get_irqs_for_action", return_value=[]), \
         patch.object(sensord.select, "poll", return_value=poller), \
         patch.object(sensord.os, "read", return_value=batched), \
         patch.object(sensord.os, "close"), \
         patch.object(sensord.fcntl, "ioctl", side_effect=fake_ioctl), \
         patch.object(accel, "read", return_value=bytes([sensord.LSM6DS3_IF_INC])), \
         patch.object(accel, "is_data_valid", return_value=True), \
         patch.object(gyro, "is_data_valid", return_value=True):
      sensord.interrupt_loop([(accel, "accelerometer", True), (gyro, "gyroscope", True)], stop)

    self.assertEqual(len(sent), 1)
    self.assertEqual(sent[0][0], "accelerometer")
    self.assertEqual(sent[0][1].accelerometer.timestamp, 222)


if __name__ == "__main__":
  unittest.main()
