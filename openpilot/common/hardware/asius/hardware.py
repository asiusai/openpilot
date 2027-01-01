import os
import socket
import struct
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

_NETLINK_GENERIC = 16
_NLMSG_DONE = 3
_NLM_F_REQUEST = 0x1
_NLM_F_DUMP = 0x300
_GENL_ID_CTRL = 0x10
_CTRL_CMD_GETFAMILY = 3
_CTRL_ATTR_FAMILY_ID = 1
_CTRL_ATTR_FAMILY_NAME = 2
_NL80211_CMD_GET_STATION = 17
_NL80211_CMD_GET_SCAN = 32
_NL80211_ATTR_IFINDEX = 3
_NL80211_ATTR_MAC = 6
_NL80211_ATTR_STA_INFO = 21
_NL80211_ATTR_BSS = 47
_NL80211_STA_INFO_SIGNAL = 7
_NL80211_BSS_BSSID = 1
_NL80211_BSS_SIGNAL_MBM = 7
_NL80211_BSS_STATUS = 9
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


def _pack_nl_attr(attr_type: int, payload: bytes) -> bytes:
  attr_len = 4 + len(payload)
  pad = (4 - (attr_len % 4)) % 4
  return struct.pack("HH", attr_len, attr_type) + payload + (b"\x00" * pad)


def _nl80211_signal_dbm(iface: str, family_id: int | None = None) -> tuple[int | None, int | None]:
  if not hasattr(socket, "AF_NETLINK"):
    return None, family_id
  try:
    ifidx = socket.if_nametoindex(iface)
  except OSError:
    return None, family_id

  try:
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, _NETLINK_GENERIC) as sock:
      sock.settimeout(0.5)
      sock.bind((0, 0))
      if family_id is None:
        nla = _pack_nl_attr(_CTRL_ATTR_FAMILY_NAME, b"nl80211\x00")
        msg = struct.pack("IHHII", 20 + len(nla), _GENL_ID_CTRL, _NLM_F_REQUEST, 1, 0) + struct.pack("BBH", _CTRL_CMD_GETFAMILY, 1, 0) + nla
        sock.send(msg)
        resp = sock.recv(4096)
        if len(resp) < 20:
          return None, None
        mlen, mtype = struct.unpack_from("IH", resp, 0)
        if mtype != _GENL_ID_CTRL or mlen > len(resp):
          return None, None
        ctrl_attrs = _parse_nl_attrs(resp, 20, mlen)
        fam_raw = ctrl_attrs.get(_CTRL_ATTR_FAMILY_ID)
        if fam_raw is None or len(fam_raw) < 2:
          return None, None
        family_id = struct.unpack_from("H", fam_raw, 0)[0]

      nla_if = _pack_nl_attr(_NL80211_ATTR_IFINDEX, struct.pack("I", ifidx))
      scan_hdr = struct.pack("IHHII", 20 + len(nla_if), family_id, _NLM_F_REQUEST | _NLM_F_DUMP, 2, 0)
      sock.send(scan_hdr + struct.pack("BBH", _NL80211_CMD_GET_SCAN, 1, 0) + nla_if)
      bssid: bytes | None = None
      scan_dbm: int | None = None
      while True:
        chunk = sock.recv(16384)
        if not chunk:
          break
        pos = 0
        done = False
        while pos + 16 <= len(chunk):
          ml, mt, _, _, _ = struct.unpack_from("IHHII", chunk, pos)
          if ml < 16 or pos + ml > len(chunk):
            done = True
            break
          if mt == _NLMSG_DONE or mt < 16:
            done = True
            break
          if mt == family_id:
            attrs = _parse_nl_attrs(chunk, pos + 20, pos + ml)
            bss_raw = attrs.get(_NL80211_ATTR_BSS)
            if bss_raw:
              bss = _parse_nl_attrs(bss_raw, 0, len(bss_raw))
              status_raw = bss.get(_NL80211_BSS_STATUS)
              if status_raw and len(status_raw) >= 4 and struct.unpack_from("I", status_raw, 0)[0] == _NL80211_BSS_STATUS_ASSOCIATED:
                bssid = bss.get(_NL80211_BSS_BSSID)
                sig_raw = bss.get(_NL80211_BSS_SIGNAL_MBM)
                if sig_raw and len(sig_raw) >= 4:
                  scan_dbm = round(struct.unpack_from("i", sig_raw, 0)[0] / 100.0)
          pos += (ml + 3) & ~3
        if done:
          break

      if bssid:
        nla_sta = nla_if + _pack_nl_attr(_NL80211_ATTR_MAC, bssid)
        sta_msg = struct.pack("IHHII", 20 + len(nla_sta), family_id, _NLM_F_REQUEST, 3, 0) + struct.pack("BBH", _NL80211_CMD_GET_STATION, 1, 0) + nla_sta
        sock.send(sta_msg)
        resp_sta = sock.recv(8192)
        if len(resp_sta) >= 20:
          ml_sta, mt_sta = struct.unpack_from("IH", resp_sta, 0)
          if mt_sta == family_id and ml_sta <= len(resp_sta):
            sta_attrs = _parse_nl_attrs(resp_sta, 20, ml_sta)
            sinfo_raw = sta_attrs.get(_NL80211_ATTR_STA_INFO)
            if sinfo_raw:
              sinfo = _parse_nl_attrs(sinfo_raw, 0, len(sinfo_raw))
              sig_sta = sinfo.get(_NL80211_STA_INFO_SIGNAL)
              if sig_sta and len(sig_sta) >= 1:
                return struct.unpack_from("b", sig_sta, 0)[0], family_id

      return scan_dbm, family_id
  except OSError:
    return None, family_id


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
    self._nl80211_family_id: int | None = None
    self._route_iface_ts = -float("inf")
    self._route_iface: str | None = None

  def _default_route_iface(self) -> str | None:
    now = time.monotonic()
    if now - self._route_iface_ts < 0.5:
      return self._route_iface
    try:
      iface = get_default_route_iface()
    except Exception:
      iface = None
    self._route_iface = iface
    self._route_iface_ts = now
    return iface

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
    if (iface := self._default_route_iface()):
      if iface.startswith(('wlan', 'wl')):
        return NetworkType.wifi
      if iface.startswith(('eth', 'en')):
        return NetworkType.ethernet
    return NetworkType.none

  def get_network_strength(self, network_type):
    if network_type == NetworkType.none:
      return NetworkStrength.unknown
    if network_type == NetworkType.ethernet:
      return NetworkStrength.great
    if network_type != NetworkType.wifi:
      return NetworkStrength.unknown

    default_iface = self._default_route_iface()
    dbm: int | None = None
    if default_iface is not None and default_iface.startswith(("wlan", "wl")):
      nl_dbm, self._nl80211_family_id = _nl80211_signal_dbm(default_iface, self._nl80211_family_id)
      if nl_dbm is not None and -110 <= nl_dbm < 0:
        dbm = nl_dbm

    if dbm is None:
      try:
        with open(PROC_NET_WIRELESS_PATH) as f:
          lines = f.readlines()[2:]
      except OSError:
        lines = []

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
