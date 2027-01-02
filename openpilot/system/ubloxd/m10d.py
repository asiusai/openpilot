"""Asius v0 GNSS bridge backed by VamOS gnssd (/run/vamos/gnssd.sock).

VamOS gnssd owns GPIO56 power control, UART14 configuration, assistance persistence,
orbit downloads, and GPS UTC clock sync. m10d translates raw UBX frames from gnssd
into openpilot cereal messages (gpsLocationExternal, ubloxGnss, ubloxRaw).
"""
import signal
import socket
import sys
import time

from openpilot.cereal import messaging
from openpilot.common.hardware.asius.vamos_ipc import HDR, connect_unix, read_frame
from openpilot.common.swaglog import cloudlog
from openpilot.system.ubloxd.ubloxd import UbloxMsgParser
from openpilot.system.ubloxd.ubx import Ubx

GNSSD_SOCKET = "/run/vamos/gnssd.sock"
OP_SUB_GNSS = 0x0001
OP_RAW_UBX = 0x0011
STALE_TIMEOUT = 1.5  # Leave headroom before the two-second consumer expiry.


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
    if len(frame) < 8:
      return None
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
      # On a 3D fix, M10 already applies its built-in 18 s GPS-UTC offset without waiting for fullyResolved.
      # Without a fix, require satellite-confirmed date, time, and leap seconds.
      time_valid = ((has_fix and pvt.valid & 3 == 3) or (pvt.valid & 7 == 7 and pvt.flags2 & 0xc0 == 0xc0)) and gps.unixTimestampMillis > 0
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


def stream_gnssd(sock: socket.socket, pm) -> None:
  sock.settimeout(0.5)
  sock.sendall(HDR.pack(0, OP_SUB_GNSS, 0))
  publisher = Publisher(pm)
  try:
    while True:
      try:
        opcode, _, payload = read_frame(sock, max_len=65536)
      except TimeoutError:
        if time.monotonic() - publisher.last_sample > STALE_TIMEOUT:
          raise TimeoutError('gnssd navigation output stalled') from None
        continue
      if opcode == OP_RAW_UBX and payload:
        raw = messaging.new_message(None, valid=True)
        raw.ubloxRaw = payload
        pm.send('ubloxRaw', raw)
        publisher.publish(payload)
      if time.monotonic() - publisher.last_sample > STALE_TIMEOUT:
        raise TimeoutError('gnssd navigation output stalled')
  finally:
    publisher.invalidate()


def main(socket_path: str = GNSSD_SOCKET) -> None:
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  pm = messaging.PubMaster(['gpsLocationExternal', 'ubloxGnss', 'ubloxRaw'])
  try:
    while True:
      sock: socket.socket | None = None
      try:
        sock = connect_unix(socket_path, timeout=2.0)
        cloudlog.info(f'm10d subscribed to {socket_path}')
        stream_gnssd(sock, pm)
      except (OSError, TimeoutError):
        cloudlog.exception('m10d gnssd stream unavailable')
      finally:
        if sock is not None:
          try:
            sock.close()
          except OSError:
            pass
      time.sleep(1.0)
  except KeyboardInterrupt:
    pass


if __name__ == '__main__':
  main()
