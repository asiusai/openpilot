import socket
import struct
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.v0 import soundd
from openpilot.selfdrive.v0.soundd import (
  ALERT_MAX_TIME,
  ALERT_RAMP_TIME,
  AUTO_VOLUME,
  AudibleAlert,
  AudiodClient,
  OFFROAD_SPEECH_VOLUME,
  PRIO_ALERT,
  PRIO_CRITICAL,
  PRIO_SPEECH,
  SHAPE_CHIME,
  SHAPE_SPEECH,
  Soundd,
)


class _FakeSM(dict):
  def __init__(self, *, started: bool = True, alert: int = AudibleAlert.none, alert_status=log.SelfdriveState.AlertStatus.normal,
               alert_type: str = "", alert_size: int = 0, active: bool = True, lane_change=log.LaneChangeState.off, now: float = 10.0):
    super().__init__()
    self.seen = {"selfdriveState": True, "deviceState": True, "modelV2": True}
    self.updated = {"selfdriveState": True, "deviceState": True, "modelV2": True}
    self.valid = {"selfdriveState": True, "deviceState": True, "modelV2": True}
    self.recv_time = {"selfdriveState": now, "deviceState": now, "modelV2": now}
    self["deviceState"] = SimpleNamespace(started=started)
    self["selfdriveState"] = SimpleNamespace(
      alertSound=SimpleNamespace(raw=alert),
      alertStatus=alert_status,
      alertType=alert_type,
      alertText2="",
      alertSize=alert_size,
      active=active,
      enabled=active,
    )
    self["modelV2"] = SimpleNamespace(meta=SimpleNamespace(laneChangeState=lane_change))


class _MockAudiod:
  def __init__(self, path: str, auto_vol: float = 0.25) -> None:
    self.path = path
    self.auto_vol = auto_vol
    self.next_id = 0
    self.events: list[tuple] = []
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
            hdr = soundd._recv_exact(conn, soundd._HDR.size)
          except OSError:
            break
          plen, op, flags = soundd._HDR.unpack(hdr)
          payload = soundd._recv_exact(conn, plen) if plen > 0 else b""
          if op == soundd.OP_PLAY_WAV:
            prio, shape, looping, vol = soundd._PLAY_WAV_PREFIX.unpack_from(payload, 0)
            wav_path = payload[soundd._PLAY_WAV_PREFIX.size:].decode("utf-8")
            self.next_id += 1
            self.events.append(("play", self.next_id, prio, shape, bool(looping), round(vol, 4), Path(wav_path).name))
            conn.sendall(soundd._HDR.pack(4, op, 0) + struct.pack("<I", self.next_id))
          elif op == soundd.OP_STOP:
            sid = struct.unpack_from("<I", payload, 0)[0]
            self.events.append(("stop", sid, flags))
            conn.sendall(soundd._HDR.pack(1, op, 0) + b"\x00")
          elif op == soundd.OP_SET_VOL:
            sid, vol = struct.unpack_from("<If", payload, 0)
            self.events.append(("vol", sid, round(vol, 4)))
            conn.sendall(soundd._HDR.pack(1, op, 0) + b"\x01")
          elif op == soundd.OP_GET_SPL:
            body = soundd._SPL.pack(1000, 0.01, 0.01, 30.0, self.auto_vol, 0, 1, b"\x00" * 6)
            conn.sendall(soundd._HDR.pack(len(body), op, 0) + body)

  def close(self) -> None:
    self._stop.set()
    try:
      self._srv.close()
    except OSError:
      pass
    self._thread.join(timeout=1.0)


class TestSounddV0(OpenpilotTestCase):
  def test_alert_play_and_critical_ramp_via_audiod(self):
    with tempfile.TemporaryDirectory() as tmp:
      sock_path = str(Path(tmp) / "audiod.sock")
      srv = _MockAudiod(sock_path, auto_vol=0.25)
      s = Soundd(audio=AudiodClient(sock_path))
      try:
        sm = _FakeSM(started=True, alert=AudibleAlert.engage, now=10.0)
        s.step(sm, 10.0)
        self.assertEqual(srv.events[-1], ("play", 1, PRIO_ALERT, SHAPE_CHIME, False, AUTO_VOLUME, "engage.wav"))

        # Critical alert queries auto-volume, plays critical.wav looping, ramps via OP_SET_VOL, then switches to critical_max.wav
        sm = _FakeSM(started=True, alert=AudibleAlert.warningImmediateSystem, now=12.0)
        s.step(sm, 12.0)
        self.assertEqual(srv.events[-1], ("play", 2, PRIO_CRITICAL, SHAPE_CHIME, True, 0.25, "critical.wav"))

        sm.updated["selfdriveState"] = False
        s.step(sm, 12.0 + ALERT_RAMP_TIME / 2)
        vol_events = [e for e in srv.events if e[0] == "vol"]
        self.assertTrue(vol_events)
        self.assertAlmostEqual(vol_events[-1][2], 0.625, places=2)

        s.step(sm, 12.0 + ALERT_MAX_TIME + 0.1)
        self.assertEqual(srv.events[-1][6], "critical_max.wav")
        self.assertEqual(srv.events[-1][2], PRIO_CRITICAL)

        # Clearing a looping alert finishes the current loop cleanly
        sm = _FakeSM(started=True, alert=AudibleAlert.none, now=25.0)
        s.step(sm, 25.0)
        self.assertEqual(srv.events[-1][0], "stop")
        self.assertTrue(srv.events[-1][2] & soundd.STOP_AT_LOOP_END)
      finally:
        s.audio.close()
        srv.close()

  def test_voice_alerts_offroad_and_onroad_volumes(self):
    with tempfile.TemporaryDirectory() as tmp:
      sock_path = str(Path(tmp) / "audiod.sock")
      srv = _MockAudiod(sock_path)
      s = Soundd(audio=AudiodClient(sock_path))
      s.params.put_bool("VoiceAlertsEnabled", True, block=True)
      try:
        sm = _FakeSM(
          started=True,
          alert=AudibleAlert.none,
          alert_type="driverDistracted1/warning",
          alert_size=1,
          now=10.0,
        )
        s.step(sm, 10.0)
        voice_plays = [e for e in srv.events if e[0] == "play" and e[2] == PRIO_SPEECH]
        self.assertEqual(len(voice_plays), 1)
        self.assertEqual(voice_plays[0][3], SHAPE_SPEECH)
        self.assertEqual(voice_plays[0][5], AUTO_VOLUME)

        # Offroad voice alert uses fixed OFFROAD_SPEECH_VOLUME
        s.params.put("Offroad_TemperatureTooHigh", {"text": "hot"}, block=True)
        s.voice.next_poll = 0.0
        s.voice.active_stream_id = 0
        s.voice.next_speech = 0.0
        sm_off = _FakeSM(started=False, alert=AudibleAlert.none, now=20.0)
        s.step(sm_off, 20.0)
        voice_plays = [e for e in srv.events if e[0] == "play" and e[2] == PRIO_SPEECH]
        self.assertEqual(len(voice_plays), 2)
        self.assertAlmostEqual(voice_plays[1][5], OFFROAD_SPEECH_VOLUME, places=4)
      finally:
        s.audio.close()
        srv.close()

  def test_soundd_offroad_param_key_is_valid(self):
    s = Soundd()
    self.assertIsInstance(s.params.get_bool("IsOffroad"), bool)
