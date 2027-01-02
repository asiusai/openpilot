import os
import socket
import struct
import time
from pathlib import Path
from typing import Any

from openpilot.common.hardware.base import HardwareBase, NetworkStrength, NetworkType, ThermalConfig

POWERD_PROFILE_IDLE = 0
POWERD_PROFILE_ACTIVE = 1
POWERD_PROFILE_BUILD = 2
_PROFILE_NAMES = {
  POWERD_PROFILE_IDLE: "idle",
  POWERD_PROFILE_ACTIVE: "active",
  POWERD_PROFILE_BUILD: "build",
}

PROC_NET_WIRELESS_PATH = "/proc/net/wireless"
SOC_SERIAL_PATH = "/sys/devices/soc0/serial_number"
THERMAL_SYS_DIR = "/sys/devices/virtual/thermal"

_NETLINK_GENERIC = 16
_NLMSG_DONE, _NLM_F_REQUEST, _NLM_F_DUMP, _GENL_ID_CTRL = 3, 0x1, 0x300, 0x10
_CTRL_CMD_GETFAMILY, _CTRL_ATTR_FAMILY_ID, _CTRL_ATTR_FAMILY_NAME = 3, 1, 2
_NL80211_CMD_GET_STATION, _NL80211_CMD_GET_SCAN = 17, 32
_NL80211_ATTR_IFINDEX, _NL80211_ATTR_MAC, _NL80211_ATTR_STA_INFO, _NL80211_ATTR_BSS = 3, 6, 21, 47
_NL80211_STA_INFO_SIGNAL, _NL80211_BSS_BSSID, _NL80211_BSS_SIGNAL_MBM, _NL80211_BSS_STATUS = 7, 1, 7, 9
_NL80211_BSS_STATUS_ASSOCIATED = 1


def _parse_nl_attrs(buf: bytes, start: int, end: int) -> dict[int, bytes]:
  attrs: dict[int, bytes] = {}
  pos = start
  while pos + 4 <= end:
    attr_len, attr_type = struct.unpack_from("HH", buf, pos)
    if attr_len < 4 or pos + attr_len > end:
      break
    attrs[attr_type & 0x3FFF] = buf[pos + 4:pos + attr_len]
    pos += (attr_len + 3) & ~3
  return attrs


def _nl_attr(attr_type: int, payload: bytes) -> bytes:
  attr_len = 4 + len(payload)
  return struct.pack("HH", attr_len, attr_type) + payload + b"\x00" * (-attr_len % 4)


def _genl_msg(mtype: int, cmd: int, flags: int, seq: int, payload: bytes) -> bytes:
  return struct.pack("IHHII", 20 + len(payload), mtype, flags, seq, 0) + struct.pack("BBH", cmd, 1, 0) + payload


def _nl80211_signal_dbm(iface: str, family_id: int | None = None) -> tuple[int | None, int | None]:
  if not hasattr(socket, "AF_NETLINK"):
    return None, family_id
  try:
    ifidx = socket.if_nametoindex(iface)
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, _NETLINK_GENERIC) as sock:
      sock.settimeout(0.5)
      sock.bind((0, 0))
      if family_id is None:
        sock.send(_genl_msg(_GENL_ID_CTRL, _CTRL_CMD_GETFAMILY, _NLM_F_REQUEST, 1, _nl_attr(_CTRL_ATTR_FAMILY_NAME, b"nl80211\x00")))
        resp = sock.recv(4096)
        mlen, mtype = struct.unpack_from("IH", resp, 0) if len(resp) >= 20 else (0, 0)
        fam_raw = _parse_nl_attrs(resp, 20, mlen).get(_CTRL_ATTR_FAMILY_ID) if mtype == _GENL_ID_CTRL and mlen <= len(resp) else None
        if not fam_raw or len(fam_raw) < 2:
          return None, None
        family_id = struct.unpack_from("H", fam_raw, 0)[0]

      nla_if = _nl_attr(_NL80211_ATTR_IFINDEX, struct.pack("I", ifidx))
      sock.send(_genl_msg(family_id, _NL80211_CMD_GET_SCAN, _NLM_F_REQUEST | _NLM_F_DUMP, 2, nla_if))
      bssid: bytes | None = None
      scan_dbm: int | None = None
      done = False
      while not done and (chunk := sock.recv(16384)):
        pos = 0
        while pos + 16 <= len(chunk):
          ml, mt = struct.unpack_from("IH", chunk, pos)
          if ml < 16 or pos + ml > len(chunk) or mt == _NLMSG_DONE or mt < 16:
            done = True
            break
          if mt == family_id and (bss_raw := _parse_nl_attrs(chunk, pos + 20, pos + ml).get(_NL80211_ATTR_BSS)):
            bss = _parse_nl_attrs(bss_raw, 0, len(bss_raw))
            status_raw = bss.get(_NL80211_BSS_STATUS)
            if status_raw and len(status_raw) >= 4 and struct.unpack_from("I", status_raw, 0)[0] == _NL80211_BSS_STATUS_ASSOCIATED:
              bssid = bss.get(_NL80211_BSS_BSSID)
              sig_raw = bss.get(_NL80211_BSS_SIGNAL_MBM)
              if sig_raw and len(sig_raw) >= 4:
                scan_dbm = round(struct.unpack_from("i", sig_raw, 0)[0] / 100.0)
          pos += (ml + 3) & ~3

      if bssid:
        sock.send(_genl_msg(family_id, _NL80211_CMD_GET_STATION, _NLM_F_REQUEST, 3, nla_if + _nl_attr(_NL80211_ATTR_MAC, bssid)))
        resp_sta = sock.recv(8192)
        ml_sta, mt_sta = struct.unpack_from("IH", resp_sta, 0) if len(resp_sta) >= 20 else (0, 0)
        if mt_sta == family_id and ml_sta <= len(resp_sta):
          if sinfo_raw := _parse_nl_attrs(resp_sta, 20, ml_sta).get(_NL80211_ATTR_STA_INFO):
            if (sig_sta := _parse_nl_attrs(sinfo_raw, 0, len(sinfo_raw)).get(_NL80211_STA_INFO_SIGNAL)):
              return struct.unpack_from("b", sig_sta, 0)[0], family_id

      return scan_dbm, family_id
  except OSError:
    return None, family_id


def _proc_wireless_dbm(default_iface: str | None) -> int | None:
  try:
    lines = Path(PROC_NET_WIRELESS_PATH).read_text().splitlines()[2:]
  except OSError:
    return None
  for line in lines:
    if ":" not in line:
      continue
    iface, rest = line.split(":", 1)
    iface, parts = iface.strip(), rest.split()
    if len(parts) < 3 or (default_iface and default_iface.startswith(("wlan", "wl")) and iface != default_iface):
      continue
    try:
      level = int(float(parts[2]))
    except ValueError:
      continue
    if level > 63:
      level -= 256
    if -110 <= level < 0:
      return level
  return None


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
      vid, pid = int((hub / "idVendor").read_text(), 16), int((hub / "idProduct").read_text(), 16)
    except (OSError, ValueError):
      vid, pid = 0, 0
    radio = f"{hub.name}.4"
    return (vid, pid) == (0x1A40, 0x0101) and device != hub and device.name != radio and not device.name.startswith(f"{radio}.")
  return False


class _SysfsThermalConfig(ThermalConfig):
  _CPU_ZONES = tuple(f"cpu{i}-thermal" for i in range(8))
  _GPU_ZONES = ("gpuss0-thermal", "gpuss1-thermal")
  _DSP_ZONE = "nspss0-thermal"
  _DDR_ZONE = "ddr-thermal"

  def __init__(self, thermal_dir: str = THERMAL_SYS_DIR):
    super().__init__()
    self._thermal_dir = thermal_dir
    self._fds: dict[str, int] = {}

  def _open_zones(self) -> None:
    wanted = set(self._CPU_ZONES) | set(self._GPU_ZONES) | {self._DSP_ZONE, self._DDR_ZONE}
    try:
      entries = os.listdir(self._thermal_dir)
    except OSError:
      return
    for name in entries:
      if not name.startswith("thermal_zone"):
        continue
      zdir = os.path.join(self._thermal_dir, name)
      try:
        ztype = Path(zdir, "type").read_text().strip()
      except OSError:
        continue
      if ztype in wanted and ztype not in self._fds:
        try:
          self._fds[ztype] = os.open(os.path.join(zdir, "temp"), os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
          pass

  def _read_c(self, name: str) -> float:
    fd = self._fds.get(name)
    if fd is None:
      return 0.0
    try:
      raw = os.pread(fd, 32, 0).decode("ascii", errors="ignore").strip()
      return float(raw) / 1000.0 if raw else 0.0
    except (OSError, ValueError):
      return 0.0

  def get_msg(self) -> dict[str, Any]:
    if not self._fds:
      self._open_zones()
    return {
      "cpuTempC": [self._read_c(z) for z in self._CPU_ZONES],
      "gpuTempC": [self._read_c(z) for z in self._GPU_ZONES],
      "dspTempC": self._read_c(self._DSP_ZONE),
      "memoryTempC": self._read_c(self._DDR_ZONE),
    }


class HardwareAsius(HardwareBase):
  def __init__(self):
    super().__init__()
    self._serial: str | None = None
    self._nl80211_family_id: int | None = None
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

  def uninstall(self):
    Path("/data/__system_reset__").touch()
    os.sync()
    self.reboot()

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
    dbm: int | None = None
    if iface and iface.startswith(("wlan", "wl")):
      nl_dbm, self._nl80211_family_id = _nl80211_signal_dbm(iface, self._nl80211_family_id)
      if nl_dbm is not None and -110 <= nl_dbm < 0:
        dbm = nl_dbm
    if dbm is None:
      dbm = _proc_wireless_dbm(iface)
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
    return _SysfsThermalConfig()

  def set_power_profile(self, profile: int) -> None:
    from openpilot.system.asius.vamos import vamos_request
    vamos_request("setPowerProfile", {"profile": _PROFILE_NAMES.get(profile, "active")})

  def set_power_save(self, powersave_enabled):
    self.set_power_profile(POWERD_PROFILE_IDLE if powersave_enabled else POWERD_PROFILE_ACTIVE)
