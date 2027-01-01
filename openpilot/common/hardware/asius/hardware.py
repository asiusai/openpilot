import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from openpilot.common.hardware.base import NetworkStrength, NetworkType, ThermalConfig, ThermalZone
from openpilot.common.hardware.comma.hardware import HardwareComma, get_default_route_iface

# openpilot invokes VamOS hardware helpers via sudo -n (VamOS docs/runtime.md, "VamOS helpers").
VAMOS_HARDWARE = ["sudo", "-n", "/usr/bin/vamos-hardware"]
THERMAL_BASE_PATH = "/sys/devices/virtual/thermal"
PROC_NET_WIRELESS_PATH = "/proc/net/wireless"
SOC_SERIAL_PATH = "/sys/devices/soc0/serial_number"


def is_external_usb_device(device: Path, ctrl: Path | None, asius_hardware: bool,
                           usb_devices_path: Path = Path("/sys/bus/usb/devices")) -> bool:
  if device.name.startswith("usb") or ctrl is None:
    return False  # Root hubs are present even when no cable is connected.
  if ctrl.name in ("a600000.ssusb", "a600000.usb"):
    return True
  if asius_hardware:
    # Dragon's second port shares the onboard hub. Port 4 is the fixed radio.
    hub = usb_devices_path / device.name.split(".")[0]
    try:
      vid = int((hub / "idVendor").read_text(), 16)
      pid = int((hub / "idProduct").read_text(), 16)
    except (OSError, ValueError):
      vid, pid = 0, 0
    onboard_hub = (vid, pid) == (0x1A40, 0x0101)
    radio = f"{hub.name}.4"
    return onboard_hub and device != hub and device.name != radio and not device.name.startswith(f"{radio}.")
  return False


@dataclass
class _AsiusThermalZone(ThermalZone):
  _fd: int = field(default=-1, init=False, repr=False)

  def _resolve_zone(self) -> int:
    if self.zone_number < 0:
      try:
        for n in os.listdir(THERMAL_BASE_PATH):
          if not n.startswith("thermal_zone"):
            continue
          try:
            with open(os.path.join(THERMAL_BASE_PATH, n, "type")) as f:
              if f.read().strip() == self.name:
                self.zone_number = int(n.removeprefix("thermal_zone"))
                break
          except (OSError, ValueError):
            continue
      except OSError:
        pass
    return self.zone_number

  def _close_fd(self) -> None:
    if self._fd >= 0:
      try:
        os.close(self._fd)
      except OSError:
        pass
      self._fd = -1

  def _open_fd(self) -> int:
    if self._fd >= 0:
      return self._fd
    zone = self._resolve_zone()
    if zone < 0:
      return -1
    try:
      self._fd = os.open(f"{THERMAL_BASE_PATH}/thermal_zone{zone}/temp", os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
      self._fd = -1
    return self._fd

  def read(self) -> float:
    for _ in range(2):
      fd = self._open_fd()
      if fd < 0:
        return 0.
      try:
        raw = os.pread(fd, 32, 0)
        return int(raw) / self.scale
      except (OSError, ValueError):
        self._close_fd()
    return 0.

  def __del__(self) -> None:
    self._close_fd()


class _AsiusThermalConfig(ThermalConfig):
  OFFROAD_SAMPLE_INTERVAL_S = 2.0
  OFFROAD_FAST_TEMP_C = 65.0

  def __init__(self, *args, is_power_save: Callable[[], bool] = lambda: False, **kwargs):
    super().__init__(*args, **kwargs)
    self._is_power_save = is_power_save
    self._last_msg: dict[str, Any] | None = None
    self._last_max_temp = 0.0
    self._last_sample_ts = -float("inf")

  def get_msg(self):
    now = time.monotonic()
    if (self._last_msg is not None and
        self._is_power_save() and
        self._last_max_temp < self.OFFROAD_FAST_TEMP_C and
        now - self._last_sample_ts < self.OFFROAD_SAMPLE_INTERVAL_S):
      return self._last_msg
    msg = super().get_msg()
    max_temp = 0.0
    for v in msg.values():
      if isinstance(v, list):
        if v:
          max_temp = max(max_temp, *v)
      elif v > max_temp:
        max_temp = v
    self._last_msg = msg
    self._last_max_temp = max_temp
    self._last_sample_ts = now
    return msg


class HardwareAsius(HardwareComma):
  def __init__(self):
    super().__init__()
    self._power_save = False
    self._serial: str | None = None

  @cached_property
  def amplifier(self):
    return None

  def get_device_type(self):
    return "v0"

  def get_screen_brightness(self):
    return 0

  def get_current_power_draw(self):
    return 0

  def get_som_power_draw(self):
    return 0

  def get_modem_state(self) -> dict:
    return {}

  def get_modem_temperatures(self):
    return []

  def get_modem_data_usage(self):
    return -1, -1

  def get_network_info(self):
    return None

  def get_network_metered(self, network_type) -> bool:
    return network_type not in (NetworkType.none, NetworkType.wifi, NetworkType.ethernet)

  def get_network_type(self):
    try:
      if (iface := get_default_route_iface()):
        if iface.startswith(('wlan', 'wl')):
          return NetworkType.wifi
        if iface.startswith(('eth', 'en')):
          return NetworkType.ethernet
    except Exception:
      pass
    return NetworkType.none

  def get_network_strength(self, network_type):
    if network_type == NetworkType.none:
      return NetworkStrength.unknown
    if network_type == NetworkType.ethernet:
      return NetworkStrength.great
    if network_type != NetworkType.wifi:
      return NetworkStrength.unknown

    try:
      default_iface = get_default_route_iface()
    except Exception:
      default_iface = None
    try:
      with open(PROC_NET_WIRELESS_PATH) as f:
        lines = f.readlines()[2:]
    except OSError:
      return NetworkStrength.unknown

    dbm = None
    for line in lines:
      if ":" not in line:
        continue
      iface, rest = line.split(":", 1)
      iface = iface.strip()
      parts = rest.split()
      if len(parts) < 3:
        continue
      if default_iface is not None and default_iface.startswith(("wlan", "wl")) and iface != default_iface:
        continue
      try:
        level = int(float(parts[2]))
      except ValueError:
        continue
      if level > 63:
        level -= 256
      if -110 <= level < 0:
        dbm = level
        break

    if dbm is None:
      return NetworkStrength.unknown
    return self.parse_strength(120 + max(-100, min(-20, dbm)))

  def get_serial(self):
    if self._serial is None:
      with open(SOC_SERIAL_PATH) as serial_file:
        self._serial = serial_file.read().strip()
    return self._serial

  def get_thermal_config(self):
    return _AsiusThermalConfig(
      cpu=[_AsiusThermalZone(f"cpu{i}-thermal") for i in range(8)],
      gpu=[_AsiusThermalZone("gpuss0-thermal"), _AsiusThermalZone("gpuss1-thermal")],
      dsp=_AsiusThermalZone("nspss0-thermal"),
      memory=_AsiusThermalZone("ddr-thermal"),
      is_power_save=lambda: self._power_save,
    )

  def set_power_save(self, powersave_enabled):
    # Big CPUs, governors, idle latency of the DSP and model CPUs, and the DSP and camera IRQs.
    subprocess.run([*VAMOS_HARDWARE, "power-save", "on" if powersave_enabled else "off"], check=True)
    self._power_save = bool(powersave_enabled)

  def initialize_hardware(self):
    subprocess.run([*VAMOS_HARDWARE, "initialize"], check=True)

  def reset_internal_panda(self):
    subprocess.run([*VAMOS_HARDWARE, "panda-reset"], check=True)

  def recover_internal_panda(self):
    subprocess.run([*VAMOS_HARDWARE, "panda-reset", "--bootloader"], check=True)
