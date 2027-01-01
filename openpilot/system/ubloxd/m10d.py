"""Onboard UART14 M10 GNSS receiver transport for Asius. Receiver configuration is RAM-only.

The receiver forgets its time, position, and satellite orbits without power. Assistance saves them on the device and
restores them at the next start, so the first fix does not wait for the slow satellite download.
"""
import ctypes
import fcntl
import glob
import json
import math
import os
import queue
import select
import signal
import struct
import sys
import threading
import time
from collections import deque
from datetime import datetime, UTC
from pathlib import Path

from openpilot.cereal import messaging
from openpilot.common.serial import Serial
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import atomic_write
from openpilot.system.asius.service_hosts import api_origin
from openpilot.system.ubloxd.ubloxd import UbloxMsgParser, UbxFramer
from openpilot.system.ubloxd.ubx import Ubx


GNSS_PORT = Path('/dev/gnss')
TLMM = '/sys/bus/platform/devices/f100000.pinctrl'
GNSS_PWR_EN_GPIO = 56
POWER_ON_DELAY = 0.1
INIT_BAUDRATE = 38400
BAUDRATE = 115200
CFG_UART1_BAUDRATE = 0x40520001
ASSIST_NAME = 'onboard'
GPIOHANDLE_REQUEST_OUTPUT = 0x2
GPIO_GET_LINEHANDLE_IOCTL = 0xc16cb403
GPIOHANDLE_SET_LINE_VALUES_IOCTL = 0xc040b409
CONFIG = {
  0x30210001: (2, 200),  # CFG-RATE-MEAS: 5 Hz. At 10 Hz the receiver drops epochs when it tracks many satellites.
  0x30210002: (2, 1),    # CFG-RATE-NAV
  0x20110021: (1, 4),    # CFG-NAVSPG-DYNMODEL: automotive
  0x10110025: (1, 1),    # CFG-NAVSPG-ACKAIDING: confirm assistance messages and database dumps
  0x10740001: (1, 1),    # CFG-UART1OUTPROT-UBX
  0x10740002: (1, 0),    # CFG-UART1OUTPROT-NMEA
  0x20910007: (1, 1),    # CFG-MSGOUT-UBX_NAV_PVT_UART1: every epoch
  0x20910016: (1, 5),    # CFG-MSGOUT-UBX_NAV_SAT_UART1: 1 Hz
  0x2091035a: (1, 5),    # CFG-MSGOUT-UBX_MON_RF_UART1: 1 Hz, noise and interference, only in ubloxRaw
  0x1041000d: (1, 1),    # CFG-ITFM-ENABLE: interference detection
  0x10230001: (1, 1),    # CFG-ANA-USE_ANA: predict orbits for about three days from received ones
  0x1031000d: (1, 0),    # CFG-SIGNAL-BDS_B1_ENA: off; 1561 MHz widens the RF band across board spurs
  0x1031000f: (1, 1),    # CFG-SIGNAL-BDS_B1C_ENA: BeiDou B1C on 1575.42 MHz with GPS and Galileo
  0x10310025: (1, 0),    # CFG-SIGNAL-GLO_ENA: off; 1602 MHz widens the RF band
}
STALE_TIMEOUT = 1.5  # Leave headroom for reads and scheduling before the two-second consumer expiry.

ASSIST_DIR = Path('/data/gnss')  # For each receiver: the navigation database and the last position, as UBX frames
CLOCK_STATE = Path('/run/vamos-clock.json')
MGA_GPS, MGA_INI, MGA_ACK, MGA_DBD = b'\x13\x00', b'\x13\x40', b'\x13\x60', b'\x13\x80'
FIRST_SAVE = 30.       # s after the first fix
SAVE_INTERVAL = 300.   # s
DOWNLOAD_SAVE = 60.    # s after a download, when the receiver has calculated its orbit predictions
DUMP_TIMEOUT = 30.     # s
POSITION_MAX_AGE = 7 * 24 * 3600.  # s
POSITION_ACCURACY = 100_000 * 100  # cm
ORBITS_PATH = '/v1/gnss/ubx-mga-gps-eph'  # UBX-MGA-GPS-EPH messages, 76 bytes each
ORBITS_INTERVAL = 3600.  # s, while there is no fix
ORBITS_RETRY = (10., 600.)  # s, first and longest wait after a failure
ORBITS_MAX_BYTES = 16384
ORBITS_FETCH_DEADLINE = 30.  # s, total wall-clock budget including slow trickle responses


class _GpioHandleRequest(ctypes.Structure):
  _fields_ = [
    ('lineoffsets', ctypes.c_uint32 * 64),
    ('flags', ctypes.c_uint32),
    ('default_values', ctypes.c_uint8 * 64),
    ('consumer_label', ctypes.c_char * 32),
    ('lines', ctypes.c_uint32),
    ('fd', ctypes.c_int),
  ]


class _GpioHandleData(ctypes.Structure):
  _fields_ = [('values', ctypes.c_uint8 * 64)]


class GnssPower:
  """Hold GNSS_PWR_EN (GPIO56) high while UART14 is open.

  Enter before opening /dev/gnss and exit after closing it so Linux keeps
  UART14 TX (GPIO58) driven low whenever GNSS_PWR_EN is low.
  """
  def __init__(self, pin: int = GNSS_PWR_EN_GPIO, label: str = 'm10d'):
    self.pin = pin
    self.label = label
    self.fd = -1

  def __enter__(self):
    chips = glob.glob(f'{TLMM}/gpiochip*')
    if not chips:
      raise FileNotFoundError(f'TLMM gpiochip not found under {TLMM}')
    req = _GpioHandleRequest()
    req.lineoffsets[0] = self.pin
    req.flags = GPIOHANDLE_REQUEST_OUTPUT
    req.default_values[0] = 1
    req.consumer_label = self.label.encode('utf-8')[:31]
    req.lines = 1
    chip_fd = os.open(f'/dev/{os.path.basename(chips[0])}', os.O_RDWR)
    try:
      fcntl.ioctl(chip_fd, GPIO_GET_LINEHANDLE_IOCTL, req)
    finally:
      os.close(chip_fd)
    self.fd = int(req.fd)
    time.sleep(POWER_ON_DELAY)
    return self

  def __exit__(self, *args) -> None:
    if self.fd >= 0:
      try:
        fcntl.ioctl(self.fd, GPIOHANDLE_SET_LINE_VALUES_IOCTL, _GpioHandleData())
      except OSError:
        pass
      try:
        os.close(self.fd)
      finally:
        self.fd = -1


def packet(cls: int, mid: int, payload: bytes = b'') -> bytes:
  body = bytes((cls, mid)) + struct.pack('<H', len(payload)) + payload
  a = b = 0
  for value in body:
    a = (a + value) & 255
    b = (b + a) & 255
  return b'\xb5\x62' + body + bytes((a, b))


class M10:
  def __init__(self, tty: Serial):
    self.tty = tty
    self.framer = UbxFramer()

  def read_available(self, timeout: float = 0.1) -> bytes:
    ready, _, _ = select.select([self.tty.fd], [], [], max(0.0, timeout))
    if not ready:
      return b''
    try:
      return os.read(self.tty.fd, 4096)
    except BlockingIOError:
      return b''

  def receive(self, timeout: float = 0.1) -> list[bytes]:
    return self.framer.add_data(time.monotonic(), self.read_available(timeout))

  def request(self, cls: int, mid: int, payload: bytes = b'', timeout: float = 2.0) -> bytes:
    target = bytes((cls, mid))
    self.tty.write(packet(cls, mid, payload))
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
      for frame in self.receive(min(0.1, remaining)):
        if frame[2:4] == target:
          return frame[6:-2]
        if frame[2:4] in (b'\x05\x00', b'\x05\x01') and frame[6:-2] == target:
          if frame[3] == 0:
            raise ValueError('M10 rejected configuration')
          return b''
    raise TimeoutError('M10 response timeout')

  def configure(self) -> None:
    version = None
    for _ in range(6):
      try:
        version = self.request(0x0a, 0x04, timeout=0.5)
        break
      except TimeoutError:
        pass
    if version is None:
      raise TimeoutError('M10 response timeout')
    if len(version) < 40 or version[30:40].rstrip(b'\0') != b'000A0000' or b'PROTVER=34.10' not in version:
      raise ValueError('Unsupported GNSS receiver')
    # Raise UART1 baudrate in RAM so 1 Hz NAV-SAT/MON-RF bursts do not delay NAV-PVT.
    self.tty.write(packet(0x06, 0x8a, b'\x00\x01\x00\x00' + struct.pack('<II', CFG_UART1_BAUDRATE, BAUDRATE)))
    self.tty.flush()
    time.sleep(0.02)
    self.tty.baudrate = BAUDRATE
    self.tty.reset_input_buffer()
    self.framer.reset()
    payload = b'\x00\x01\x00\x00'  # RAM layer only
    for key, (size, value) in CONFIG.items():
      payload += struct.pack('<I', key) + value.to_bytes(size, 'little')
    self.request(0x06, 0x8a, payload)
    items = (*CONFIG.items(), (CFG_UART1_BAUDRATE, (4, BAUDRATE)))
    # Poll all RAM configuration keys in one UBX-CFG-VALGET round-trip.
    reply = self.request(0x06, 0x8b, b'\x00\x00\x00\x00' + b''.join(struct.pack('<I', key) for key, _ in items))
    pos = 4
    expected_len = 4 + sum(4 + size for _, (size, _) in items)
    if len(reply) != expected_len:
      raise ValueError('M10 configuration readback failed')
    for key, (size, value) in items:
      if reply[pos:pos + 4] != struct.pack('<I', key) or int.from_bytes(reply[pos + 4:pos + 4 + size], 'little') != value:
        raise ValueError('M10 configuration readback failed')
      pos += 4 + size
    self.tty.reset_input_buffer()
    self.framer.reset()


def position_packet(pvt: Ubx.NavPvt) -> bytes:
  return packet(*MGA_INI, struct.pack('<BB2xiiiI', 0x01, 0, pvt.lat, pvt.lon, pvt.height // 10, POSITION_ACCURACY))


def time_packet() -> bytes | None:
  """Current UTC, only after VamOS corrected the clock in this boot. The restored boot clock can be days old."""
  try:
    state = json.loads(CLOCK_STATE.read_text())
    if 'source' not in state:
      return None
    # VamOS removes a negative offset slowly. Until then the clock is wrong by up to that offset.
    pending = abs(float(state['offset'])) if state['correction'] == 'slew' else 0.
    accuracy = math.ceil(2. + pending)
  except (OSError, ValueError, KeyError, TypeError, OverflowError):
    return None
  if accuracy > 0xffff:
    return None
  now = datetime.now(UTC)
  return packet(*MGA_INI, struct.pack('<BBBbHBBBBBxIHxxI', 0x10, 0, 0, -128, now.year, now.month, now.day, now.hour, now.minute, now.second,
                                      now.microsecond * 1000, accuracy, 0))


def download_orbits() -> list[bytes]:
  import requests  # Slow import. Keep it out of the receiver start.

  with requests.get(api_origin() + ORBITS_PATH, timeout=(5, 20), allow_redirects=False, stream=True) as response:
    if response.status_code != 200:
      raise ValueError(f'Orbit service returned {response.status_code}')
    deadline = time.monotonic() + ORBITS_FETCH_DEADLINE
    data = bytearray()
    # Yield often enough to enforce the total deadline against trickle responses.
    for chunk in response.iter_content(512):
      if time.monotonic() >= deadline:
        raise TimeoutError('Orbit response exceeded its total deadline')
      data.extend(chunk)
      if len(data) > ORBITS_MAX_BYTES:
        raise ValueError('Oversized orbit response')
  # Pass only GPS ephemeris messages to the receiver.
  frames = [f for f in UbxFramer().add_data(0., bytes(data)) if f[2:4] == MGA_GPS and len(f) == 76 and f[6] == 1]
  if not frames:
    raise ValueError('No orbits in the response')
  return frames


class OrbitDownload:
  """Optional current orbits from the Asius API. A separate thread, so a slow or missing network never delays the receiver."""
  def __init__(self):
    self.results: queue.SimpleQueue[list[bytes] | None] = queue.SimpleQueue()
    self.running = False
    self.next_try = 0.
    self.retry = ORBITS_RETRY[0]

  def worker(self) -> None:
    result = None
    try:
      result = download_orbits()
    except Exception as e:  # No network, disabled API, or service failure. The receiver works without this data.
      cloudlog.info(f'M10 orbit download failed: {type(e).__name__}')
    finally:
      self.results.put(result)

  def start(self) -> None:
    if not self.running and time.monotonic() >= self.next_try:
      self.running = True
      threading.Thread(target=self.worker, name='m10-orbits', daemon=True).start()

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
    cloudlog.info(f'M10 received {len(result)} orbits')
    return result


class Assistance:
  def __init__(self, tty: Serial, name: str):
    self.tty = tty
    self.path = ASSIST_DIR / f'{name}.ubx'  # A database is valid only for the receiver that made it.
    self.position_path = ASSIST_DIR / f'{name}.position.ubx'
    self.pending: deque[bytes] = deque()
    self.started = False
    self.utc_saved = False
    self.position: bytes | None = None
    self.dump: list[bytes] | None = None
    self.dump_start = 0.
    self.next_save: float | None = None
    self.next_time = 0.
    self.orbits = OrbitDownload()

  def load(self) -> None:
    for path, kind, max_age in ((self.position_path, MGA_INI, POSITION_MAX_AGE), (self.path, MGA_DBD, math.inf)):
      try:
        data = path.read_bytes()
        age = datetime.now(UTC).timestamp() - path.stat().st_mtime
      except OSError:
        continue
      if age < max_age:
        # The framer drops damaged frames.
        self.pending.extend(f for f in UbxFramer().add_data(0., data) if f[2:4] == kind)
    cloudlog.info(f'M10 restoring {len(self.pending)} assistance messages')

  def save(self, path: Path, data: bytes) -> None:
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      with atomic_write(str(path), 'wb', overwrite=True) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    except OSError:
      cloudlog.exception('M10 assistance save failed')

  def receive(self, frame: bytes, pvt: Ubx.NavPvt | None = None) -> None:
    kind, payload = frame[2:4], frame[6:-2]
    if kind == b'\x01\x07' and len(payload) == 92:
      self.navigation(pvt if pvt is not None else Ubx.NavPvt.from_bytes(payload))
    elif kind == MGA_DBD and self.dump is not None:
      self.dump.append(frame)
    elif kind == MGA_ACK and len(payload) == 8 and payload[3] == MGA_DBD[1] and self.dump is not None:
      # This acknowledgment ends a dump and holds its message count.
      if self.dump and struct.unpack_from('<I', payload, 4)[0] == len(self.dump):
        self.save(self.path, b''.join(self.dump))
        if self.position is not None:
          self.save(self.position_path, self.position)
        cloudlog.info(f'M10 saved {len(self.dump)} assistance messages')
      self.dump = None

  def navigation(self, pvt: Ubx.NavPvt) -> None:
    now = time.monotonic()
    time_known = pvt.valid & 3 == 3
    fully_resolved = pvt.valid & 7 == 7
    if not self.started:
      self.started = True
      self.utc_saved = fully_resolved
      if not time_known:  # A receiver that kept power still has newer data.
        self.load()
    if not time_known and now >= self.next_time:
      self.next_time = now + 1.
      if (msg := time_packet()) is not None:
        self.tty.write(msg)

    if pvt.flags & 1 and pvt.fix_type == 3 and not pvt.flags3 & 1:
      if self.position is None:
        self.next_save = now + FIRST_SAVE
      self.position = position_packet(pvt)
      if fully_resolved and not self.utc_saved:
        # Persist the sky UTC leap-second subframe soon after it first arrives so future starts do not wait for it.
        self.utc_saved = True
        self.next_save = min(self.next_save, now + 5.) if self.next_save is not None else now + 5.
    elif time_known:  # The receiver checks the age of orbits against its time.
      self.orbits.start()

    if self.next_save is not None and now >= self.next_save and not self.pending:
      self.next_save = now + SAVE_INTERVAL if self.position is not None else None
      self.request_dump()

  def request_dump(self) -> None:
    self.dump, self.dump_start = [], time.monotonic()
    self.tty.write(packet(*MGA_DBD))

  def update(self) -> None:
    """Send a little at a time: the receiver has a small input buffer and no flow control."""
    if orbits := self.orbits.poll():
      self.pending.extend(orbits)
      # Save them without a fix too: the next start can be in a car without internet.
      if self.next_save is None:
        self.next_save = time.monotonic() + DOWNLOAD_SAVE
    for _ in range(min(2, len(self.pending))):
      self.tty.write(self.pending.popleft())
    if self.dump is not None and time.monotonic() - self.dump_start > DUMP_TIMEOUT:
      self.dump = None


class Publisher:
  def __init__(self, pm):
    self.pm = pm
    self.parser = UbloxMsgParser()
    self.last_epoch: int | None = None
    self.last_time_known = False
    self.last_sample = time.monotonic()

  def invalidate(self) -> None:
    msg = messaging.new_message('gpsLocationExternal', valid=False)
    msg.gpsLocationExternal.source = 'ublox'
    self.pm.send('gpsLocationExternal', msg)

  def publish(self, frame: bytes) -> Ubx.NavPvt | None:
    kind = frame[2:4]
    if kind == b'\x01\x07':
      if len(frame) != 100:
        return None
      pvt = Ubx.NavPvt.from_bytes(frame[6:-2])
      time_known = bool(pvt.valid & 3)
      # iTOW wraps weekly. Duplicated or out-of-order epochs must not refresh a fix,
      # while UTC assistance can step iTOW by more than half a week on startup.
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
      # Without a fix, the time can be our own assistance. Report UTC only after satellites confirm date, time, and leap seconds.
      confirmed = has_fix or pvt.flags2 & 0xc0 == 0xc0
      time_valid = pvt.valid & 7 == 7 and gps.unixTimestampMillis > 0 and confirmed
      msg.valid = has_fix or time_valid
      gps.hasFix = has_fix
      if not time_valid:
        gps.unixTimestampMillis = 0
      self.pm.send('gpsLocationExternal', msg)
      return pvt
    elif kind == b'\x01\x35' and len(frame) >= 16 and len(frame) == 16 + frame[11] * 12:
      result = self.parser.parse_frame(frame)
      if result is not None:
        self.pm.send(*result)
    return None


def run_receiver(tty: Serial, pm, name: str) -> None:
  receiver = M10(tty)
  receiver.configure()
  cloudlog.info(f'M10 GNSS configured at 5 Hz ({BAUDRATE} baud)')
  publisher = Publisher(pm)
  assistance = Assistance(tty, name)
  try:
    while True:
      frames = receiver.receive(timeout=0.5)
      if frames:
        raw = messaging.new_message(None, valid=True)
        raw.ubloxRaw = b''.join(frames)
        pm.send('ubloxRaw', raw)
      for frame in frames:
        pvt = publisher.publish(frame)
        assistance.receive(frame, pvt=pvt)
      assistance.update()
      if time.monotonic() - publisher.last_sample > STALE_TIMEOUT:
        raise TimeoutError('M10 navigation output stalled')
  finally:
    publisher.invalidate()


def main() -> None:
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  pm = messaging.PubMaster(['gpsLocationExternal', 'ubloxGnss', 'ubloxRaw'])
  try:
    while True:
      if GNSS_PORT.exists():
        try:
          with GnssPower(), Serial(str(GNSS_PORT), baudrate=INIT_BAUDRATE, timeout=0.1, exclusive=True) as tty:
            run_receiver(tty, pm, ASSIST_NAME)
        except (OSError, ValueError, TimeoutError):
          cloudlog.exception('M10 GNSS unavailable')
      time.sleep(1)
  except KeyboardInterrupt:
    pass


if __name__ == '__main__':
  main()
