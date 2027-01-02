import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from openpilot.common.hardware.base import NetworkStrength, NetworkType, ThermalConfig
from openpilot.common.hardware.comma.hardware import HardwareComma, get_default_route_iface

POWERD_SOCKET = "/run/vamos/powerd.sock"
POWERD_OP_GET_STATE = 0x0001
POWERD_OP_SET_PROFILE = 0x0002
POWERD_PROFILE_IDLE = 0
POWERD_PROFILE_ACTIVE = 1
_POWERD_HDR = struct.Struct("<IHH")
_POWERD_STATE = struct.Struct("<Q8f2ffffIIH7B23s4s")
assert _POWERD_STATE.size == 104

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


@dataclass(frozen=True)
class PowerdState:
  cpu_c: list[float]
  gpu_c: list[float]
  dsp_c: float
  ddr_c: float
  max_temp_c: float
  serial: str


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise OSError("powerd closed connection")
    buf.extend(chunk)
  return bytes(buf)


class _PowerdClient:
  def __init__(self, path: str = POWERD_SOCKET) -> None:
    self.path = path
    self._sock: socket.socket | None = None

  def close(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None

  def _rpc(self, op: int, payload: bytes = b"") -> bytes:
    frame = _POWERD_HDR.pack(len(payload), op, 0) + payload
    for attempt in range(2):
      try:
        if self._sock is None:
          sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
          try:
            sock.settimeout(1.0)
            sock.connect(self.path)
          except OSError:
            sock.close()
            raise
          self._sock = sock
        self._sock.sendall(frame)
        rlen, _, _ = _POWERD_HDR.unpack(_recv_exact(self._sock, _POWERD_HDR.size))
        return _recv_exact(self._sock, rlen) if rlen > 0 else b""
      except OSError:
        self.close()
        if attempt:
          raise
    raise OSError("powerd unreachable")

  def get_state(self) -> PowerdState:
    raw = self._rpc(POWERD_OP_GET_STATE)
    if len(raw) < _POWERD_STATE.size:
      raise OSError(f"short powerd reply: {len(raw)}")
    fields = _POWERD_STATE.unpack_from(raw, 0)
    cpu_c = [float(x) for x in fields[1:9]]
    gpu_c = [float(x) for x in fields[9:11]]
    dsp_c = float(fields[11])
    ddr_c = float(fields[12])
    max_temp_c = float(fields[13])
    serial_len = min(int(fields[23]), 23)
    serial = fields[24][:serial_len].decode("utf-8", errors="ignore").strip()
    return PowerdState(cpu_c=cpu_c, gpu_c=gpu_c, dsp_c=dsp_c, ddr_c=ddr_c, max_temp_c=max_temp_c, serial=serial)

  def set_profile(self, profile: int) -> None:
    self._rpc(POWERD_OP_SET_PROFILE, bytes([profile & 0xFF]))


class _PowerdThermalConfig(ThermalConfig):
  OFFROAD_SAMPLE_INTERVAL_S = 2.0
  OFFROAD_FAST_TEMP_C = 65.0

  def __init__(self, client: _PowerdClient, is_power_save: Callable[[], bool] = lambda: False):
    super().__init__()
    self._client = client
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
    try:
      state = self._client.get_state()
      msg: dict[str, Any] = {
        "cpuTempC": state.cpu_c,
        "gpuTempC": state.gpu_c,
        "dspTempC": state.dsp_c,
        "memoryTempC": state.ddr_c,
      }
      max_temp = max(state.max_temp_c, *state.cpu_c, *state.gpu_c, state.dsp_c, state.ddr_c)
    except OSError:
      if self._last_msg is not None:
        return self._last_msg
      msg = {"cpuTempC": [0.0] * 8, "gpuTempC": [0.0, 0.0], "dspTempC": 0.0, "memoryTempC": 0.0}
      max_temp = 0.0
    self._last_msg = msg
    self._last_max_temp = max_temp
    self._last_sample_ts = now
    return msg


class HardwareAsius(HardwareComma):
  def __init__(self, powerd_socket: str | None = None):
    super().__init__()
    self._powerd = _PowerdClient(powerd_socket or POWERD_SOCKET)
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
      try:
        serial = self._powerd.get_state().serial
        if serial:
          self._serial = serial
      except OSError:
        pass
      if self._serial is None:
        with open(SOC_SERIAL_PATH) as serial_file:
          self._serial = serial_file.read().strip()
    return self._serial

  def get_thermal_config(self):
    return _PowerdThermalConfig(self._powerd, is_power_save=lambda: self._power_save)

  def set_power_save(self, powersave_enabled):
    profile = POWERD_PROFILE_IDLE if powersave_enabled else POWERD_PROFILE_ACTIVE
    self._powerd.set_profile(profile)
    self._power_save = bool(powersave_enabled)

  def initialize_hardware(self):
    # VamOS powerd --init applies Dragon boot hardware configuration in /etc/runit/1.
    pass

  def reset_internal_panda(self):
    # VamOS mcud owns Panda reset.
    pass

  def recover_internal_panda(self):
    # VamOS mcud owns Panda firmware recovery.
    pass
