import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from openpilot.common.hardware import usb
from openpilot.common.hardware.asius import hardware
from openpilot.common.hardware.base import NetworkStrength, NetworkType


def _pack_powerd_state(cpu_c: list[float], gpu_c: list[float], dsp_c: float, ddr_c: float, serial: str) -> bytes:
  serial_b = serial.encode("utf-8")[:23]
  padded = serial_b.ljust(23, b"\x00")
  max_t = max(*cpu_c, *gpu_c, dsp_c, ddr_c)
  return hardware._POWERD_STATE.pack(
    12345,
    *cpu_c,
    *gpu_c,
    dsp_c,
    ddr_c,
    max_t,
    12400,
    450,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    len(serial_b),
    padded,
    b"\x00" * 4,
  )


class _MockPowerd:
  def __init__(self, path: str, serial: str = "3615161049") -> None:
    self.path = path
    self.serial = serial
    self.temp_c = 45.0
    self.state_calls = 0
    self.profiles: list[int] = []
    self._stop = threading.Event()
    self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self._srv.bind(path)
    self._srv.listen(4)
    self._srv.settimeout(0.1)
    self._thread = threading.Thread(target=self._serve, daemon=True)
    self._thread.start()

  def _serve(self) -> None:
    while not self._stop.is_set():
      try:
        conn, _ = self._srv.accept()
      except TimeoutError:
        continue
      except OSError:
        break
      with conn:
        conn.settimeout(0.5)
        while not self._stop.is_set():
          try:
            hdr = hardware._recv_exact(conn, hardware._POWERD_HDR.size)
          except OSError:
            break
          plen, op, _ = hardware._POWERD_HDR.unpack(hdr)
          payload = hardware._recv_exact(conn, plen) if plen > 0 else b""
          if op == hardware.POWERD_OP_GET_STATE:
            self.state_calls += 1
            body = _pack_powerd_state([self.temp_c] * 8, [self.temp_c] * 2, self.temp_c, self.temp_c, self.serial)
            conn.sendall(hardware._POWERD_HDR.pack(len(body), op, 0) + body)
          elif op == hardware.POWERD_OP_SET_PROFILE:
            self.profiles.append(payload[0] if payload else 0)
            conn.sendall(hardware._POWERD_HDR.pack(1, op, 0) + b"\x00")

  def close(self) -> None:
    self._stop.set()
    try:
      self._srv.close()
    except OSError:
      pass
    self._thread.join(timeout=1.0)


class TestHardwareAsius(unittest.TestCase):
  def test_powerd_client_reads_state_serial_and_sets_profile(self):
    with tempfile.TemporaryDirectory() as tmp:
      sock_path = str(Path(tmp) / "powerd.sock")
      srv = _MockPowerd(sock_path, serial="3615161049")
      hw = hardware.HardwareAsius(powerd_socket=sock_path)
      try:
        self.assertEqual(hw.get_serial(), "3615161049")
        # Serial is cached after first read
        srv.serial = "9999999999"
        self.assertEqual(hw.get_serial(), "3615161049")

        hw.set_power_save(True)
        hw.set_power_save(False)
        self.assertEqual(srv.profiles, [hardware.POWERD_PROFILE_IDLE, hardware.POWERD_PROFILE_ACTIVE])
      finally:
        hw._powerd.close()
        srv.close()

  def test_thermal_config_throttles_offroad_below_65c(self):
    with tempfile.TemporaryDirectory() as tmp:
      sock_path = str(Path(tmp) / "powerd.sock")
      srv = _MockPowerd(sock_path)
      client = hardware._PowerdClient(sock_path)
      power_save = [True]
      now = [100.0]
      cfg = hardware._PowerdThermalConfig(client, is_power_save=lambda: power_save[0])
      try:
        with mock.patch.object(hardware.time, "monotonic", side_effect=lambda: now[0]):
          self.assertEqual(cfg.get_msg()["cpuTempC"], [45.0] * 8)
          self.assertEqual(srv.state_calls, 1)

          # Cached while offroad (< 65 C) and < 2.0 s elapsed
          now[0] = 101.5
          srv.temp_c = 50.0
          self.assertEqual(cfg.get_msg()["cpuTempC"], [45.0] * 8)
          self.assertEqual(srv.state_calls, 1)

          # Refreshes at 2.0 s
          now[0] = 102.0
          self.assertEqual(cfg.get_msg()["cpuTempC"], [50.0] * 8)
          self.assertEqual(srv.state_calls, 2)

          # Immediately resamples when leaving power save (onroad)
          power_save[0] = False
          now[0] = 102.5
          srv.temp_c = 52.0
          self.assertEqual(cfg.get_msg()["cpuTempC"], [52.0] * 8)
          self.assertEqual(srv.state_calls, 3)

          # Above 65 C, even in power save, samples every call without throttling
          power_save[0] = True
          now[0] = 104.5
          srv.temp_c = 66.0
          self.assertEqual(cfg.get_msg()["cpuTempC"], [66.0] * 8)
          self.assertEqual(srv.state_calls, 4)

          now[0] = 105.0
          srv.temp_c = 67.0
          self.assertEqual(cfg.get_msg()["cpuTempC"], [67.0] * 8)
          self.assertEqual(srv.state_calls, 5)
      finally:
        client.close()
        srv.close()

  def test_get_network_strength_prefers_nl80211_and_falls_back_to_proc(self):
    hw = hardware.HardwareAsius()
    self.assertEqual(hw.get_network_strength(NetworkType.none), NetworkStrength.unknown)
    self.assertEqual(hw.get_network_strength(NetworkType.ethernet), NetworkStrength.great)

    with mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
         mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(-48, 23)):
      self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.good)
      self.assertEqual(hw._nl80211_family_id, 23)
    with mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
         mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(-44, 23)):
      self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.great)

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

      wireless.write_text("h1\nh2\n wlan0: 0000   70.  -35.  -256        0      0      0      0      0        0\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.great)

      wireless.write_text("h1\nh2\n wlan0: 0000   50.  196.  0        0      0      0      0      0        0\n")
      with mock.patch.object(hardware, "PROC_NET_WIRELESS_PATH", str(wireless)), \
           mock.patch.object(hardware, "get_default_route_iface", return_value="wlan0"), \
           mock.patch.object(hardware, "_nl80211_signal_dbm", return_value=(None, 23)):
        self.assertEqual(hw.get_network_strength(NetworkType.wifi), NetworkStrength.good)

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

  def test_get_serial_falls_back_to_sysfs_when_powerd_absent(self):
    with tempfile.TemporaryDirectory() as tmp:
      serial_path = Path(tmp) / "serial_number"
      serial_path.write_text("0xdeadbeef\n")
      hw = hardware.HardwareAsius(powerd_socket=str(Path(tmp) / "missing.sock"))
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
