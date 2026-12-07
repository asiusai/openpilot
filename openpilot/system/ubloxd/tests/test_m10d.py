import json
import os
import struct
import tempfile
import time
from datetime import datetime, UTC
from pathlib import Path
from unittest.mock import patch

import requests

from openpilot.common.test import OpenpilotTestCase
from openpilot.system.ubloxd import m10d
from openpilot.system.ubloxd.m10d import MGA_ACK, MGA_DBD, MGA_GPS, MGA_INI, Assistance, Publisher, packet


def pvt(valid=0, fix=False, flags2=0, i_tow=1000):
  data = bytearray(92)
  struct.pack_into('<IHBBBBBB', data, 0, i_tow, 2026, 12, 7, 12, 0, 0, valid)
  data[20], data[21], data[22] = (3, 1, flags2) if fix else (0, 0, flags2)
  struct.pack_into('<iii', data, 24, 267_200_000, 583_800_000, 60_000)
  return packet(0x01, 0x07, bytes(data))


def dump_end(count):
  return packet(*MGA_ACK, struct.pack('<BBBBI', 1, 0, 0, MGA_DBD[1], count))


class FakeResponse:
  def __init__(self, data, status=200):
    self.data, self.status_code = data, status

  def __enter__(self):
    return self

  def __exit__(self, *args):
    pass

  def iter_content(self, size):
    return (self.data[i:i + size] for i in range(0, len(self.data), size))


class FakeTty:
  def __init__(self):
    self.sent = []

  def write(self, data):
    self.sent.append(data)


class FakePubMaster:
  def __init__(self):
    self.sent = []

  def send(self, service, msg):
    self.sent.append(msg)


class TestM10Assistance(OpenpilotTestCase):
  def setup_method(self):
    self.tmp = tempfile.TemporaryDirectory()
    root = Path(self.tmp.name)
    self.patches = [patch.object(m10d, 'ASSIST_DIR', root / 'gnss'), patch.object(m10d, 'CLOCK_STATE', root / 'clock.json'),
                    patch.object(m10d, 'api_origin', return_value='https://api.invalid'), patch('requests.get', side_effect=requests.ConnectionError)]
    self.get = [p.start() for p in self.patches][-1]
    self.tty = FakeTty()
    self.assistance = Assistance(self.tty, 'receiver')
    self.orbits = [packet(*MGA_DBD, bytes([i]) * 84) for i in range(5)]

  def teardown_method(self):
    for p in self.patches:
      p.stop()
    self.tmp.cleanup()

  def save(self, count=None):
    a = Assistance(FakeTty(), 'receiver')
    a.receive(pvt(valid=7, fix=True))
    a.request_dump()
    for frame in self.orbits:
      a.receive(frame)
    a.receive(dump_end(len(self.orbits) if count is None else count))

  def restore(self):
    self.assistance.receive(pvt())
    for _ in range(10):
      self.assistance.update()
    return self.tty.sent

  def test_round_trip(self):
    self.save()
    sent = self.restore()
    assert sent[1:] == self.orbits
    assert sent[0][2:4] == MGA_INI
    assert struct.unpack_from('<iii', sent[0], 10) == (583_800_000, 267_200_000, 6_000)

  def test_incomplete_dump_keeps_the_saved_file(self):
    self.save()
    before = self.assistance.path.read_bytes()
    self.orbits = self.orbits[:2]
    self.save(count=5)
    assert self.assistance.path.read_bytes() == before

  def test_damaged_file(self):
    self.save()
    data = bytearray(self.assistance.path.read_bytes())
    data[-20] ^= 0xff
    self.assistance.path.write_bytes(data)
    assert self.restore()[1:] == self.orbits[:-1]

  def test_old_position_is_not_restored(self):
    self.save()
    old = datetime.now(UTC).timestamp() - m10d.POSITION_MAX_AGE - 1
    os.utime(self.assistance.position_path, (old, old))
    assert self.restore() == self.orbits

  def test_running_receiver_is_not_restored(self):
    self.save()
    self.assistance.receive(pvt(valid=7))
    self.assistance.update()
    assert self.tty.sent == []

  def test_saves_after_fix(self):
    self.assistance.receive(pvt(valid=7, fix=True))
    assert self.tty.sent == []
    self.assistance.next_save = 0.
    self.assistance.receive(pvt(valid=7, fix=True))
    assert self.tty.sent == [packet(*MGA_DBD)]

  def test_other_receiver_is_not_restored(self):
    self.save()
    self.assistance = Assistance(self.tty, 'other')
    assert self.restore() == []

  def test_time_needs_a_corrected_clock(self):
    assert m10d.time_packet() is None
    m10d.CLOCK_STATE.write_text(json.dumps({'bootId': 'x'}))  # restored boot clock
    assert m10d.time_packet() is None
    m10d.CLOCK_STATE.write_text(json.dumps({'source': 'nts', 'offset': 90000., 'correction': 'forward'}))
    assert struct.unpack_from('<H', m10d.time_packet(), 6 + 16)[0] == 2
    m10d.CLOCK_STATE.write_text(json.dumps({'source': 'nts', 'offset': -40.5, 'correction': 'slew'}))
    assert struct.unpack_from('<H', m10d.time_packet(), 6 + 16)[0] == 43

  def test_injected_time_is_not_published_as_gps_time(self):
    pm = FakePubMaster()
    publisher = Publisher(pm)
    publisher.publish(pvt(valid=7))
    publisher.publish(pvt(valid=7, flags2=0xc0, i_tow=1100))
    publisher.publish(pvt(valid=7, fix=True, i_tow=1200))
    assert [m.valid for m in pm.sent] == [False, True, True]
    assert [m.gpsLocationExternal.unixTimestampMillis > 0 for m in pm.sent] == [False, True, True]
    assert [m.gpsLocationExternal.hasFix for m in pm.sent] == [False, False, True]

  def wait_for_download(self):
    deadline = time.monotonic() + 5
    while self.assistance.orbits.running and time.monotonic() < deadline:
      self.assistance.update()
    assert not self.assistance.orbits.running

  def test_downloaded_orbits(self):
    orbits = [packet(*MGA_GPS, bytes([1, 0, i]) + bytes(65)) for i in range(1, 4)]
    # A receiver command in the response must not reach the receiver.
    self.get.side_effect = [FakeResponse(b''.join(orbits) + packet(0x06, 0x04, bytes(4)))]
    self.assistance.receive(pvt())
    assert not self.assistance.orbits.running  # no time yet
    self.assistance.receive(pvt(valid=7))
    self.wait_for_download()
    for _ in range(5):
      self.assistance.update()
    assert self.tty.sent == orbits
    self.assistance.receive(pvt(valid=7))
    assert not self.assistance.orbits.running

  def test_no_download_with_fix(self):
    self.assistance.receive(pvt(valid=7, fix=True))
    assert not self.assistance.orbits.running

  def test_download_failures_are_soft(self):
    failures = [requests.ConnectionError(), requests.Timeout(), requests.exceptions.SSLError(), FakeResponse(b'', 503),
                FakeResponse(b'<html>captive portal</html>'), FakeResponse(bytes(m10d.ORBITS_MAX_BYTES + 1))]
    self.get.side_effect = failures
    waits = []
    for _ in failures:
      self.assistance.orbits.next_try = 0.
      self.assistance.receive(pvt(valid=7))
      waits.append(self.assistance.orbits.retry)
      self.wait_for_download()
      assert self.assistance.orbits.next_try > time.monotonic()
    assert self.tty.sent == []
    assert waits == [10., 20., 40., 80., 160., 320.]

  def test_disabled_api_is_soft(self):
    with patch.object(m10d, 'api_origin', side_effect=RuntimeError('disabled')):
      self.assistance.receive(pvt(valid=7))
      self.wait_for_download()
    assert self.get.call_count == 0 and self.tty.sent == []

  def test_downloaded_orbits_are_saved_without_a_fix(self):
    self.get.side_effect = [FakeResponse(packet(*MGA_GPS, bytes([1, 0, 1]) + bytes(65)))]
    self.assistance.receive(pvt(valid=7))
    self.wait_for_download()
    self.assistance.update()
    self.tty.sent.clear()
    self.assistance.receive(pvt(valid=7))
    assert self.tty.sent == []
    self.assistance.next_save = 0.
    self.assistance.receive(pvt(valid=7))
    assert self.tty.sent == [packet(*MGA_DBD)]
    for frame in self.orbits:
      self.assistance.receive(frame)
    self.assistance.receive(dump_end(len(self.orbits)))
    assert self.assistance.next_save is None
    assert not self.assistance.position_path.exists()
    self.assistance = Assistance(self.tty, 'receiver')
    self.tty.sent.clear()
    assert self.restore() == self.orbits

  def test_save_without_a_fix_keeps_the_old_position(self):
    self.save()
    before = self.assistance.position_path.read_bytes()
    self.assistance.request_dump()
    self.assistance.receive(self.orbits[0])
    self.assistance.receive(dump_end(1))
    assert self.assistance.position_path.read_bytes() == before
    assert self.assistance.path.read_bytes() == self.orbits[0]
