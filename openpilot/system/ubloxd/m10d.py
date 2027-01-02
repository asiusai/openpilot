"""Onboard UBX-M10050 GNSS transport over mainline Linux /dev/gnss0 (gnss-ubx).

Kernel gnss-ubx automatically manages GPIO56 power (regulator-fixed) on open/close:
opening /dev/gnss0 powers the M10 on, and closing it powers the M10 completely off.
m10d configures RAM-only 5 Hz UBX output, persists AssistNow data, publishes
gpsLocationExternal/ubloxGnss/ubloxRaw, and feeds GPS UTC samples to chronyd
over /run/chrony-gps/gnss0.sock so offline time sync still flows through vamos-clock.
"""
from collections import deque
from datetime import datetime, UTC
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import socket
import struct
import sys
import threading
import time

from openpilot.cereal import messaging
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import atomic_write
from openpilot.system.asius.service_hosts import api_origin
from openpilot.system.ubloxd.ubloxd import UbloxMsgParser, UbxFramer
from openpilot.system.ubloxd.ubx import Ubx

GNSS_DEV = Path("/dev/gnss0")
CHRONY_SOCK = "/run/chrony-gps/gnss0.sock"
CHRONY_SOCK_MAGIC = 0x534F434B
ASSIST_NAME = "onboard"
ASSIST_DIR = Path("/data/gnss")
LEGACY_ASSIST_DIR = Path("/data/vamos/gnss")
CLOCK_STATE = Path("/run/vamos-clock.json")

# RAM-only M10 configuration (stays at 38400 baud to match kernel gnss-ubx serdev)
CONFIG = {
  0x30210001: (2, 200),  # CFG-RATE-MEAS: 5 Hz
  0x30210002: (2, 1),    # CFG-RATE-NAV
  0x20110021: (1, 4),    # CFG-NAVSPG-DYNMODEL: automotive
  0x10110025: (1, 1),    # CFG-NAVSPG-ACKAIDING
  0x10740001: (1, 1),    # CFG-UART1OUTPROT-UBX
  0x10740002: (1, 0),    # CFG-UART1OUTPROT-NMEA
  0x20910007: (1, 1),    # CFG-MSGOUT-UBX_NAV_PVT_UART1: every epoch (5 Hz)
  0x20910016: (1, 5),    # CFG-MSGOUT-UBX_NAV_SAT_UART1: 1 Hz
  0x2091035a: (1, 5),    # CFG-MSGOUT-UBX_MON_RF_UART1: 1 Hz
  0x1041000d: (1, 1),    # CFG-ITFM-ENABLE
  0x10230001: (1, 1),    # CFG-ANA-USE_ANA
  0x1031000d: (1, 0),    # CFG-SIGNAL-BDS_B1_ENA: off
  0x1031000f: (1, 1),    # CFG-SIGNAL-BDS_B1C_ENA: on
  0x10310025: (1, 0),    # CFG-SIGNAL-GLO_ENA: off
}
STALE_TIMEOUT = 1.5

MGA_GPS, MGA_INI, MGA_ACK, MGA_DBD = b"\x13\x00", b"\x13\x40", b"\x13\x60", b"\x13\x80"
FIRST_SAVE = 30.0
SAVE_INTERVAL = 300.0
DOWNLOAD_SAVE = 60.0
DUMP_TIMEOUT = 30.0
POSITION_MAX_AGE = 7 * 24 * 3600.0
POSITION_ACCURACY = 100_000 * 100  # cm
ORBITS_PATH = "/v1/gnss/ubx-mga-gps-eph"
ORBITS_INTERVAL = 3600.0
ORBITS_RETRY = (10.0, 600.0)
ORBITS_MAX_BYTES = 16384
ORBITS_FETCH_DEADLINE = 30.0


def packet(cls: int, mid: int, payload: bytes = b"") -> bytes:
  body = bytes((cls, mid)) + struct.pack("<H", len(payload)) + payload
  a = b = 0
  for value in body:
    a = (a + value) & 255
    b = (b + a) & 255
  return b"\xb5\x62" + body + bytes((a, b))


class GnssLink:
  """Direct non-blocking read/write over mainline Linux /dev/gnss0 (gnss-ubx)."""

  def __init__(self, dev_path: Path = GNSS_DEV) -> None:
    self.dev_path = dev_path
    self.dev_fd: int = -1

  def __enter__(self) -> "GnssLink":
    self.dev_fd = os.open(str(self.dev_path), os.O_RDWR | os.O_NONBLOCK)
    return self

  def __exit__(self, *args) -> None:
    self.close()

  def close(self) -> None:
    if self.dev_fd >= 0:
      try:
        os.close(self.dev_fd)
      except OSError:
        pass
      self.dev_fd = -1

  def read_available(self, timeout: float = 0.1) -> bytes:
    ready, _, _ = select.select([self.dev_fd], [], [], max(0.0, timeout))
    if not ready:
      return b""
    try:
      return os.read(self.dev_fd, 4096)
    except BlockingIOError:
      return b""

  def write(self, data: bytes) -> None:
    view = memoryview(data)
    while view:
      try:
        n = os.write(self.dev_fd, view)
        if n <= 0:
          raise OSError("short write to /dev/gnss0")
        view = view[n:]
      except BlockingIOError:
        _, writable, _ = select.select([], [self.dev_fd], [], 0.5)
        if not writable:
          raise TimeoutError("write timeout on /dev/gnss0") from None


class M10:
  def __init__(self, link: GnssLink) -> None:
    self.link = link
    self.framer = UbxFramer()

  def receive(self, timeout: float = 0.1) -> list[bytes]:
    return self.framer.add_data(time.monotonic(), self.link.read_available(timeout))

  def request(self, cls: int, mid: int, payload: bytes = b"", timeout: float = 2.0) -> bytes:
    target = bytes((cls, mid))
    self.link.write(packet(cls, mid, payload))
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
      for frame in self.receive(min(0.1, remaining)):
        if frame[2:4] == target:
          return frame[6:-2]
        if frame[2:4] in (b"\x05\x00", b"\x05\x01") and frame[6:-2] == target:
          if frame[3] == 0:
            raise ValueError("M10 rejected configuration")
          return b""
    raise TimeoutError("M10 response timeout")

  def configure(self) -> None:
    version = None
    for _ in range(8):
      try:
        version = self.request(0x0a, 0x04, timeout=0.5)
        break
      except TimeoutError:
        pass
    if version is None:
      raise TimeoutError("M10 MON-VER timeout")
    if len(version) < 40 or version[30:40].rstrip(b"\0") != b"000A0000" or b"PROTVER=34.10" not in version:
      raise ValueError("Unsupported GNSS receiver")

    payload = b"\x00\x01\x00\x00"  # RAM layer only
    for key, (size, value) in CONFIG.items():
      payload += struct.pack("<I", key) + value.to_bytes(size, "little")
    self.request(0x06, 0x8a, payload)

    # Verify all RAM keys in one UBX-CFG-VALGET round-trip.
    items = tuple(CONFIG.items())
    reply = self.request(0x06, 0x8b, b"\x00\x00\x00\x00" + b"".join(struct.pack("<I", key) for key, _ in items))
    pos = 4
    expected_len = 4 + sum(4 + size for _, (size, _) in items)
    if len(reply) != expected_len:
      raise ValueError("M10 configuration readback length mismatch")
    for key, (size, value) in items:
      if reply[pos:pos + 4] != struct.pack("<I", key) or int.from_bytes(reply[pos + 4:pos + 4 + size], "little") != value:
        raise ValueError("M10 configuration readback value mismatch")
      pos += 4 + size
    self.framer.reset()


def position_packet(pvt: Ubx.NavPvt) -> bytes:
  return packet(*MGA_INI, struct.pack("<BB2xiiiI", 0x01, 0, pvt.lat, pvt.lon, pvt.height // 10, POSITION_ACCURACY))


def time_packet() -> bytes | None:
  """Current UTC, only after VamOS synced the clock in this boot."""
  try:
    state = json.loads(CLOCK_STATE.read_text())
    if "source" not in state:
      return None
    pending = abs(float(state["offset"])) if state.get("correction") == "slew" else 0.0
    accuracy = math.ceil(2.0 + pending)
  except (OSError, ValueError, KeyError, TypeError, OverflowError):
    return None
  if accuracy > 0xffff:
    return None
  now = datetime.now(UTC)
  return packet(
    *MGA_INI,
    struct.pack(
      "<BBBbHBBBBBxIHxxI",
      0x10, 0, 0, -128,
      now.year, now.month, now.day, now.hour, now.minute, now.second,
      now.microsecond * 1000, accuracy, 0,
    ),
  )


def download_orbits() -> list[bytes]:
  import requests

  with requests.get(api_origin() + ORBITS_PATH, timeout=(5, 20), allow_redirects=False, stream=True) as response:
    if response.status_code != 200:
      raise ValueError(f"Orbit service returned {response.status_code}")
    deadline = time.monotonic() + ORBITS_FETCH_DEADLINE
    data = bytearray()
    for chunk in response.iter_content(512):
      if time.monotonic() >= deadline:
        raise TimeoutError("Orbit response exceeded deadline")
      data.extend(chunk)
      if len(data) > ORBITS_MAX_BYTES:
        raise ValueError("Oversized orbit response")
  frames = [f for f in UbxFramer().add_data(0.0, bytes(data)) if f[2:4] == MGA_GPS and len(f) == 76 and f[6] == 1]
  if not frames:
    raise ValueError("No orbits in response")
  return frames


class OrbitDownload:
  def __init__(self) -> None:
    self.results: queue.SimpleQueue[list[bytes] | None] = queue.SimpleQueue()
    self.running = False
    self.next_try = 0.0
    self.retry = ORBITS_RETRY[0]

  def worker(self) -> None:
    result = None
    try:
      result = download_orbits()
    except Exception as e:
      cloudlog.info(f"M10 orbit download failed: {type(e).__name__}")
    finally:
      self.results.put(result)

  def start(self) -> None:
    if not self.running and time.monotonic() >= self.next_try:
      self.running = True
      threading.Thread(target=self.worker, name="m10-orbits", daemon=True).start()

  def poll(self) -> list[bytes]:
    try:
      result = self.results.get_nowait()
    except queue.Empty:
      return []
    self.running = False
    if result is None:
      self.next_try = time.monotonic() + self.retry
      self.retry = min(self.retry * 2, ORBITS_RETRY[1])
      return []
    self.next_try = time.monotonic() + ORBITS_INTERVAL
    self.retry = ORBITS_RETRY[0]
    cloudlog.info(f"M10 received {len(result)} orbits")
    return result


class Assistance:
  def __init__(self, link: GnssLink, name: str) -> None:
    self.link = link
    self.name = name
    self.path = ASSIST_DIR / f"{name}.ubx"
    self.position_path = ASSIST_DIR / f"{name}.position.ubx"
    self.pending: deque[bytes] = deque()
    self.started = False
    self.utc_saved = False
    self.position: bytes | None = None
    self.dump: list[bytes] | None = None
    self.dump_start = 0.0
    self.next_save: float | None = None
    self.next_time = 0.0
    self.orbits = OrbitDownload()

  def _find_assist(self, filename: str) -> Path | None:
    for d in (ASSIST_DIR, LEGACY_ASSIST_DIR):
      p = d / filename
      if p.is_file():
        return p
    return None

  def load(self) -> None:
    for fname, kind, max_age in ((f"{self.name}.position.ubx", MGA_INI, POSITION_MAX_AGE), (f"{self.name}.ubx", MGA_DBD, math.inf)):
      path = self._find_assist(fname)
      if path is None:
        continue
      try:
        data = path.read_bytes()
        age = datetime.now(UTC).timestamp() - path.stat().st_mtime
      except OSError:
        continue
      if age < max_age:
        self.pending.extend(f for f in UbxFramer().add_data(0.0, data) if f[2:4] == kind)
    cloudlog.info(f"M10 restoring {len(self.pending)} assistance messages")

  def save(self, path: Path, data: bytes) -> None:
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      with atomic_write(str(path), "wb", overwrite=True) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    except OSError:
      cloudlog.exception("M10 assistance save failed")

  def receive(self, frame: bytes, pvt: Ubx.NavPvt | None = None) -> None:
    kind, payload = frame[2:4], frame[6:-2]
    if kind == b"\x01\x07" and len(payload) == 92:
      self.navigation(pvt if pvt is not None else Ubx.NavPvt.from_bytes(payload))
    elif kind == MGA_DBD and self.dump is not None:
      self.dump.append(frame)
    elif kind == MGA_ACK and len(payload) == 8 and payload[3] == MGA_DBD[1] and self.dump is not None:
      if self.dump and struct.unpack_from("<I", payload, 4)[0] == len(self.dump):
        self.save(self.path, b"".join(self.dump))
        if self.position is not None:
          self.save(self.position_path, self.position)
        cloudlog.info(f"M10 saved {len(self.dump)} assistance messages")
      self.dump = None

  def navigation(self, pvt: Ubx.NavPvt) -> None:
    now = time.monotonic()
    time_known = pvt.valid & 3 == 3
    fully_resolved = pvt.valid & 7 == 7
    if not self.started:
      self.started = True
      self.utc_saved = fully_resolved
      if not time_known:
        self.load()
    if not time_known and now >= self.next_time:
      self.next_time = now + 1.0
      if (msg := time_packet()) is not None:
        self.link.write(msg)

    if pvt.flags & 1 and pvt.fix_type == 3 and not pvt.flags3 & 1:
      if self.position is None:
        self.next_save = now + FIRST_SAVE
      self.position = position_packet(pvt)
      if fully_resolved and not self.utc_saved:
        self.utc_saved = True
        self.next_save = min(self.next_save, now + 5.0) if self.next_save is not None else now + 5.0
    elif time_known:
      self.orbits.start()

    if self.next_save is not None and now >= self.next_save and not self.pending:
      self.next_save = now + SAVE_INTERVAL if self.position is not None else None
      self.request_dump()

  def request_dump(self) -> None:
    self.dump, self.dump_start = [], time.monotonic()
    self.link.write(packet(*MGA_DBD))

  def update(self) -> None:
    if orbits := self.orbits.poll():
      self.pending.extend(orbits)
      if self.next_save is None:
        self.next_save = time.monotonic() + DOWNLOAD_SAVE
    for _ in range(min(2, len(self.pending))):
      self.link.write(self.pending.popleft())
    if self.dump is not None and time.monotonic() - self.dump_start > DUMP_TIMEOUT:
      self.dump = None


class Publisher:
  def __init__(self, pm) -> None:
    self.pm = pm
    self.parser = UbloxMsgParser()
    self.last_epoch: int | None = None
    self.last_time_known = False
    self.last_sample = time.monotonic()
    self.last_chrony_push = 0.0
    self._chrony_sock: socket.socket | None = None

  def _feed_chrony(self, gps_unix_s: float) -> None:
    now_mono = time.monotonic()
    if now_mono - self.last_chrony_push < 1.0:
      return
    self.last_chrony_push = now_mono
    now_sys = datetime.now(UTC).timestamp()
    sec = int(now_sys)
    usec = int((now_sys - sec) * 1_000_000)
    # chrony refclock SOCK struct sock_sample (aarch64: timeval 16B, double 8B, 4x int32 16B)
    sample = struct.pack("=qqdiiii", sec, usec, gps_unix_s - now_sys, 0, 0, 0, CHRONY_SOCK_MAGIC)
    try:
      if self._chrony_sock is None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.setblocking(False)
        self._chrony_sock = s
      self._chrony_sock.sendto(sample, CHRONY_SOCK)
    except OSError:
      pass

  def close(self) -> None:
    if self._chrony_sock is not None:
      try:
        self._chrony_sock.close()
      except OSError:
        pass
      self._chrony_sock = None

  def invalidate(self) -> None:
    msg = messaging.new_message("gpsLocationExternal", valid=False)
    msg.gpsLocationExternal.source = "ublox"
    self.pm.send("gpsLocationExternal", msg)

  def publish(self, frame: bytes) -> Ubx.NavPvt | None:
    if len(frame) < 8:
      return None
    kind = frame[2:4]
    if kind == b"\x01\x07":
      if len(frame) != 100:
        return None
      pvt = Ubx.NavPvt.from_bytes(frame[6:-2])
      time_known = bool(pvt.valid & 3)
      if self.last_epoch is not None and time_known == self.last_time_known:
        if (self.last_epoch - pvt.i_tow) % 604800000 < 60000:
          return pvt
      self.last_epoch = pvt.i_tow
      self.last_time_known = time_known
      self.last_sample = time.monotonic()
      result = self.parser._gen_nav_pvt(pvt)
      if result is None:
        return pvt
      _, msg = result
      gps = msg.gpsLocationExternal
      has_fix = bool(pvt.flags & 1) and pvt.fix_type == 3 and not pvt.flags3 & 1
      # On a 3D fix, M10 already applies its built-in 18 s GPS-UTC offset without waiting for fullyResolved.
      # Without a fix, require satellite-confirmed date, time, and leap seconds.
      time_valid = ((has_fix and pvt.valid & 3 == 3) or (pvt.valid & 7 == 7 and pvt.flags2 & 0xc0 == 0xc0)) and gps.unixTimestampMillis > 0
      msg.valid = has_fix or time_valid
      gps.hasFix = has_fix
      if not time_valid:
        gps.unixTimestampMillis = 0
      else:
        self._feed_chrony(gps.unixTimestampMillis / 1000.0)
      self.pm.send("gpsLocationExternal", msg)
      return pvt
    elif kind == b"\x01\x35" and len(frame) >= 16 and len(frame) == 16 + frame[11] * 12:
      result = self.parser.parse_frame(frame)
      if result is not None:
        self.pm.send(*result)
    return None


def run_receiver(link: GnssLink, pm, name: str = ASSIST_NAME) -> None:
  receiver = M10(link)
  receiver.configure()
  cloudlog.info("M10 GNSS configured at 5 Hz over /dev/gnss0")
  publisher = Publisher(pm)
  assistance = Assistance(link, name)
  try:
    while True:
      frames = receiver.receive(timeout=0.5)
      if frames:
        raw = messaging.new_message(None, valid=True)
        raw.ubloxRaw = b"".join(frames)
        pm.send("ubloxRaw", raw)
      for frame in frames:
        pvt = publisher.publish(frame)
        assistance.receive(frame, pvt=pvt)
      assistance.update()
      if time.monotonic() - publisher.last_sample > STALE_TIMEOUT:
        raise TimeoutError("M10 navigation output stalled")
  finally:
    publisher.invalidate()
    publisher.close()


def main(dev_path: Path = GNSS_DEV) -> None:
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  pm = messaging.PubMaster(["gpsLocationExternal", "ubloxGnss", "ubloxRaw"])
  try:
    while True:
      if dev_path.exists():
        try:
          with GnssLink(dev_path) as link:
            run_receiver(link, pm, ASSIST_NAME)
        except (OSError, ValueError, TimeoutError):
          cloudlog.exception("M10 GNSS unavailable")
      time.sleep(1.0)
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
