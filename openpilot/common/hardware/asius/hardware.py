import re
import subprocess
import time
from pathlib import Path

from openpilot.common.hardware.base import HardwareBase, NetworkStrength, NetworkType, ThermalConfig, ThermalZone

POWERD_PROFILE_IDLE = 0
POWERD_PROFILE_ACTIVE = 1
POWERD_PROFILE_BUILD = 2
_PROFILE_NAMES = {
  POWERD_PROFILE_IDLE: "idle",
  POWERD_PROFILE_ACTIVE: "active",
  POWERD_PROFILE_BUILD: "build",
}

SOC_SERIAL_PATH = "/sys/devices/soc0/serial_number"
_IW_SIGNAL_RE = re.compile(r"signal:\s*(-?\d+)\s*dBm")


def _wifi_signal_dbm(iface: str) -> int | None:
  try:
    out = subprocess.run(["iw", "dev", iface, "link"], capture_output=True, text=True, timeout=0.5, check=False).stdout
  except (OSError, subprocess.SubprocessError):
    return None
  if m := _IW_SIGNAL_RE.search(out):
    dbm = int(m.group(1))
    if -110 <= dbm < 0:
      return dbm
  return None


class HardwareAsius(HardwareBase):
  def __init__(self):
    super().__init__()
    self._serial: str | None = None
    self._route_iface_ts = -float("inf")
    self._route_iface: str | None = None

  def _default_route_iface(self) -> str | None:
    now = time.monotonic()
    if now - self._route_iface_ts < 0.5:
      return self._route_iface
    try:
      with open("/proc/net/route") as f:
        routes = [(int(r[6]), r[0]) for line in f.readlines()[1:] if (r := line.split())[1] == "00000000" and int(r[3], 16) & 0x1]
      self._route_iface = min(routes)[1] if routes else None
    except Exception:
      self._route_iface = None
    self._route_iface_ts = now
    return self._route_iface

  def get_os_version(self):
    return Path("/VERSION").read_text().strip()

  def get_device_type(self):
    return "v0"

  def reboot(self, reason=None):
    from openpilot.system.asius.vamos import vamos_request
    vamos_request("reboot", {})
    time.sleep(60)

  def shutdown(self):
    from openpilot.system.asius.vamos import vamos_request
    vamos_request("poweroff", {})
    time.sleep(60)

  def get_network_type(self):
    if iface := self._default_route_iface():
      if iface.startswith(("wlan", "wl")):
        return NetworkType.wifi
      if iface.startswith(("eth", "en")):
        return NetworkType.ethernet
    return NetworkType.none

  def get_network_strength(self, network_type):
    if network_type == NetworkType.ethernet:
      return NetworkStrength.great
    if network_type != NetworkType.wifi:
      return NetworkStrength.unknown
    iface = self._default_route_iface()
    dbm = _wifi_signal_dbm(iface) if iface and iface.startswith(("wlan", "wl")) else None
    if dbm is None:
      return NetworkStrength.unknown
    pct = 120 + max(-100, min(-20, dbm))
    return (NetworkStrength.poor if pct < 25 else NetworkStrength.moderate if pct < 50
            else NetworkStrength.good if pct < 75 else NetworkStrength.great)

  def get_serial(self):
    if self._serial is None:
      self._serial = Path(SOC_SERIAL_PATH).read_text().strip()
    return self._serial

  def get_thermal_config(self):
    return ThermalConfig(
      cpu=[ThermalZone(f"cpu{i}-thermal") for i in range(8)],
      gpu=[ThermalZone("gpuss0-thermal"), ThermalZone("gpuss1-thermal")],
      dsp=ThermalZone("nspss0-thermal"),
      memory=ThermalZone("ddr-thermal"),
    )

  def set_power_profile(self, profile: int) -> None:
    from openpilot.system.asius.vamos import vamos_request
    vamos_request("setPowerProfile", {"profile": _PROFILE_NAMES.get(profile, "active")})

  def set_power_save(self, powersave_enabled):
    self.set_power_profile(POWERD_PROFILE_IDLE if powersave_enabled else POWERD_PROFILE_ACTIVE)
