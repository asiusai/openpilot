import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openpilot.common.hardware import usb
from openpilot.common.hardware.asius import hardware
from openpilot.common.hardware.base import NetworkStrength, NetworkType


class TestHardwareAsius(unittest.TestCase):
  def test_thermal_zone_caches_fd_and_reopens_on_error(self):
    with tempfile.TemporaryDirectory() as tmp:
      zone_dir = Path(tmp) / "thermal_zone0"
      zone_dir.mkdir()
      (zone_dir / "type").write_text("cpu0-thermal\n")
      temp_file = zone_dir / "temp"
      temp_file.write_text("42500\n")

      zone = hardware._AsiusThermalZone("cpu0-thermal")
      real_open = os.open
      real_pread = os.pread
      open_count = 0

      def counting_open(path, flags, *args, **kwargs):
        nonlocal open_count
        if str(path).endswith("/temp"):
          open_count += 1
        return real_open(path, flags, *args, **kwargs)

      try:
        with mock.patch.object(hardware, "THERMAL_BASE_PATH", tmp), \
             mock.patch.object(hardware.os, "open", side_effect=counting_open):
          self.assertAlmostEqual(zone.read(), 42.5)
          temp_file.write_text("47250\n")
          self.assertAlmostEqual(zone.read(), 47.25)
          self.assertEqual(open_count, 1)

          # Simulate transient read failure: zone must close, reopen, and succeed.
          calls = [0]
          def fail_once_pread(fd, size, offset):
            calls[0] += 1
            if calls[0] == 1:
              raise OSError("stale fd")
            return real_pread(fd, size, offset)

          with mock.patch.object(hardware.os, "pread", side_effect=fail_once_pread):
            self.assertAlmostEqual(zone.read(), 47.25)
          self.assertEqual(open_count, 2)
      finally:
        zone._close_fd()

  def test_thermal_config_throttles_offroad_below_65c(self):
    temp = [45.0]
    reads = [0]

    class FakeZone:
      def read(self) -> float:
        reads[0] += 1
        return temp[0]

    power_save = [True]
    now = [100.0]
    cfg = hardware._AsiusThermalConfig(
      cpu=[FakeZone()],  # type: ignore[list-item]
      is_power_save=lambda: power_save[0],
    )

    with mock.patch.object(hardware.time, "monotonic", side_effect=lambda: now[0]):
      # Initial read at t=100.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [45.0])
      self.assertEqual(reads[0], 1)

      # Cached while offroad (< 65 C) and < 2.0 s elapsed
      now[0] = 101.5
      temp[0] = 50.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [45.0])
      self.assertEqual(reads[0], 1)

      # Refreshes at 2.0 s
      now[0] = 102.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [50.0])
      self.assertEqual(reads[0], 2)

      # Immediately resamples when leaving power save (onroad)
      power_save[0] = False
      now[0] = 102.5
      temp[0] = 52.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [52.0])
      self.assertEqual(reads[0], 3)

      # Above 65 C, even in power save, samples every call without throttling
      power_save[0] = True
      now[0] = 104.5
      temp[0] = 66.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [66.0])
      self.assertEqual(reads[0], 4)

      now[0] = 105.0
      temp[0] = 67.0
      self.assertEqual(cfg.get_msg()["cpuTempC"], [67.0])
      self.assertEqual(reads[0], 5)

  def test_get_network_strength_prefers_nl80211_and_falls_back_to_proc(self):
    hw = hardware.HardwareAsius()
    self.assertEqual(hw.get_network_strength(NetworkType.none), NetworkStrength.unknown)
    self.assertEqual(hw.get_network_strength(NetworkType.ethernet), NetworkStrength.great)

    # nl80211 live signal (-48 dBm -> 72% -> good, -44 dBm -> 76% -> great)
    with mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
         mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(-48, 23)):
      self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.good)
      self.assertEqual(hw._nl80211_family_id, 23)
    with mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
         mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(-44, 23)):
      self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.great)

    # Fallback to /proc/net/wireless when nl80211 returns None
    with tempfile.TemporaryDirectory() as tmp:
      wireless = Path(tmp) / "wireless"
      wireless.write_text("\n".join([
        "Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE",
        " face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22",
        " wlan0: 0000   58.  -52.  -256        0      0      0      0      0        0",
      ]) + "\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.good)

      # Great signal (-35 dBm -> 85%)
      wireless.write_text("h1\nh2\n wlan0: 0000   70.  -35.  -256        0      0      0      0      0        0\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.great)

      # Unsigned byte wraparound (196 - 256 = -60 dBm -> 60% -> good)
      wireless.write_text("h1\nh2\n wlan0: 0000   50.  196.  0        0      0      0      0      0        0\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.good)

      # Zero level -> unknown
      wireless.write_text("h1\nh2\n wlan0: 0000   0.  0.  0        0      0      0      0      0        0\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.unknown)

  def test_nl80211_attr_roundtrip(self):
    payload = hardware._pack_nl_attr(7, b"\xd0") + hardware._pack_nl_attr(9, (1).to_bytes(4, "little"))
    parsed = hardware._parse_nl_attrs(payload, 0, len(payload))
    self.assertEqual(parsed[7], b"\xd0")
    self.assertEqual(int.from_bytes(parsed[9], "little"), 1)

  def test_get_serial_caches_value(self):
    with tempfile.TemporaryDirectory() as tmp:
      serial_path = Path(tmp) / "serial_number"
      serial_path.write_text("0xdeadbeef\n")
      hw = hardware.HardwareAsius()
      with mock.patch.object(hardware, "SOC_SERIAL_PATH", str(serial_path)):
        self.assertEqual(hw.get_serial(), "0xdeadbeef")
        serial_path.write_text("0xchanged\n")
        self.assertEqual(hw.get_serial(), "0xdeadbeef")

  def test_usb_cable_connected_skips_sysfs_on_asius(self):
    with mock.patch.object(usb, "ASIUS_HARDWARE", True), \
         mock.patch.object(usb, "read_int", side_effect=AssertionError("must not read typec sysfs on Asius")):
      self.assertFalse(usb.cable_connected())

  def test_is_external_usb_device_filters_onboard_hub_and_radio(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      hub = root / "1-1"
      hub.mkdir()
      (hub / "idVendor").write_text("1a40\n")
      (hub / "idProduct").write_text("0101\n")
      secondary = Path("/sys/devices/platform/soc/a800000.usb")
      primary = Path("/sys/devices/platform/soc/a600000.usb")

      self.assertFalse(hardware.is_external_usb_device(root / "usb1", primary, True, root))
      self.assertTrue(hardware.is_external_usb_device(root / "2-1", primary, True, root))
      self.assertFalse(hardware.is_external_usb_device(hub, secondary, True, root))
      self.assertFalse(hardware.is_external_usb_device(root / "1-1.4", secondary, True, root))
      self.assertFalse(hardware.is_external_usb_device(root / "1-1.4.1", secondary, True, root))
      self.assertTrue(hardware.is_external_usb_device(root / "1-1.2", secondary, True, root))


if __name__ == "__main__":
  unittest.main()
