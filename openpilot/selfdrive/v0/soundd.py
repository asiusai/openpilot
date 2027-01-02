"""Asius v0 alert and voice sound client backed by VamOS audiod (/run/vamos/audiod.sock)."""
import socket
import struct
import time
from pathlib import Path

from openpilot.cereal import log, messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.soundd import (
  ALERT_MAX_TIME,
  ALERT_RAMP_TIME,
  AudibleAlert,
  MAX_VOLUME,
  MIN_VOLUME,
  check_selfdrive_timeout_alert,
  critical_max_sounds,
  sound_list,
)
from openpilot.selfdrive.ui.voice_alerts import (
  MESSAGES,
  OFFROAD_VOICES,
  RETRIGGER_SECONDS,
  SPEECH_GAP_SECONDS,
  VOICE_DIR,
  alert_voice,
)

AUDIOD_SOCKET = "/run/vamos/audiod.sock"
OP_PLAY_WAV = 0x0001
OP_STOP = 0x0003
OP_GET_SPL = 0x0004
OP_SET_VOL = 0x0007
STOP_AT_LOOP_END = 0x0100

PRIO_SPEECH = 1
PRIO_ALERT = 2
PRIO_CRITICAL = 3

SHAPE_SPEECH = 1
SHAPE_CHIME = 2

OFFROAD_SPEECH_VOLUME = 0.8
AUTO_VOLUME = -1.0  # Tells audiod to apply its internal A-weighted SPL auto-volume curve.
SOUNDS_DIR = Path(BASEDIR) / "openpilot/selfdrive/assets/sounds"

_HDR = struct.Struct("<IHH")
_PLAY_WAV_PREFIX = struct.Struct("<BBBf")
_SPL = struct.Struct("<QffffBB6s")
assert _SPL.size == 32


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise OSError("audiod closed connection")
    buf.extend(chunk)
  return bytes(buf)


class AudiodClient:
  def __init__(self, path: str = AUDIOD_SOCKET) -> None:
    self.path = path
    self._sock: socket.socket | None = None

  def close(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None

  def _rpc(self, op: int, payload: bytes = b"", flags: int = 0) -> bytes:
    frame = _HDR.pack(len(payload), op, flags) + payload
    for attempt in range(2):
      try:
        if self._sock is None:
          sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
          sock.settimeout(1.0)
          sock.connect(self.path)
          self._sock = sock
        self._sock.sendall(frame)
        rlen, _, _ = _HDR.unpack(_recv_exact(self._sock, _HDR.size))
        return _recv_exact(self._sock, rlen) if rlen > 0 else b""
      except OSError:
        self.close()
        if attempt:
          raise
    raise OSError("audiod unreachable")

  def play_wav(self, path: str, *, prio: int, shape: int, looping: bool, volume: float) -> int:
    payload = _PLAY_WAV_PREFIX.pack(prio, shape, 1 if looping else 0, float(volume)) + path.encode("utf-8")
    try:
      reply = self._rpc(OP_PLAY_WAV, payload)
      return struct.unpack_from("<I", reply, 0)[0] if len(reply) >= 4 else 0
    except OSError:
      return 0

  def stop(self, stream_id: int = 0, *, max_prio: int = 0, finish_loop: bool = False) -> None:
    flags = (max_prio & 0xFF) | (STOP_AT_LOOP_END if finish_loop else 0)
    try:
      self._rpc(OP_STOP, struct.pack("<I", stream_id), flags=flags)
    except OSError:
      pass

  def set_volume(self, stream_id: int, volume: float) -> None:
    if stream_id == 0:
      return
    try:
      self._rpc(OP_SET_VOL, struct.pack("<If", stream_id, float(volume)))
    except OSError:
      pass

  def get_auto_volume(self) -> float:
    try:
      reply = self._rpc(OP_GET_SPL)
      if len(reply) >= _SPL.size:
        vol = float(_SPL.unpack_from(reply, 0)[4])
        if MIN_VOLUME <= vol <= MAX_VOLUME:
          return vol
    except OSError:
      pass
    return 0.5


class VoiceScheduler:
  """Schedules offline openpilot voice alerts through audiod without loading PCM in Python."""

  def __init__(self, params: Params, audio: AudiodClient) -> None:
    self.params = params
    self.audio = audio
    self.enabled = False
    self.next_poll = 0.0
    self.offroad: list[str] = []
    self.announced: set[str] = set()
    self.last_played: dict[str, float] = {}
    self.next_speech = 0.0
    self.active_stream_id = 0
    self.active_until = 0.0
    self._durations: dict[str, float] = {}

  def _clip_duration(self, key: str) -> float:
    if key not in self._durations:
      path = VOICE_DIR / f"{key}.wav"
      try:
        # 48 kHz mono 16-bit PCM = 96000 bytes/sec (44-byte WAV header)
        size = max(0, path.stat().st_size - 44)
        self._durations[key] = size / 96000.0
      except OSError:
        self._durations[key] = 2.0
    return self._durations[key]

  def playing(self, now: float) -> bool:
    return self.active_stream_id != 0 and now < self.active_until

  def update(self, state, onroad: bool, critical: bool, now: float) -> None:
    if now >= self.next_poll:
      self.enabled = self.params.get_bool("VoiceAlertsEnabled")
      self.offroad = [key for param, key in OFFROAD_VOICES.items() if self.params.get(param)] if self.enabled and not onroad else []
      self.next_poll = now + 1.0

    key = alert_voice(state) if onroad else None
    active = [key] if key else ([] if onroad else self.offroad)
    self.announced.intersection_update(active)

    if not self.enabled or critical:
      if self.active_stream_id != 0:
        self.audio.stop(self.active_stream_id)
        self.active_stream_id = 0
        self.active_until = 0.0
      return

    if self.playing(now) or now < self.next_speech:
      return

    self.active_stream_id = 0
    for candidate in active:
      if (candidate in MESSAGES and candidate not in self.announced and
          now - self.last_played.get(candidate, -RETRIGGER_SECONDS) >= RETRIGGER_SECONDS):
        path = VOICE_DIR / f"{candidate}.wav"
        if not path.is_file():
          continue
        vol = AUTO_VOLUME if onroad else OFFROAD_SPEECH_VOLUME
        sid = self.audio.play_wav(str(path), prio=PRIO_SPEECH, shape=SHAPE_SPEECH, looping=False, volume=vol)
        if sid != 0:
          duration = self._clip_duration(candidate)
          self.active_stream_id = sid
          self.active_until = now + duration
          self.announced.add(candidate)
          self.last_played[candidate] = now
          self.next_speech = now + duration + SPEECH_GAP_SECONDS
          break


class Soundd:
  def __init__(self, audio: AudiodClient | None = None) -> None:
    self.params = Params()
    self.audio = audio or AudiodClient()
    self.voice = VoiceScheduler(self.params, self.audio)
    self.current_alert = AudibleAlert.none
    self.current_sound = AudibleAlert.none
    self.alert_stream_id = 0
    self.alert_started_at = 0.0
    self.alert_duration = 0.0
    self.ramp_start_volume = MIN_VOLUME
    self.ramp_start_time = 0.0
    self.last_ramp_vol = -1.0
    self.selfdrive_timeout_alert = False
    self.prev_lane_change_state = log.LaneChangeState.off
    self._sound_durations: dict[int, float] = {}

  def _sound_path(self, sound_key: int) -> Path:
    filename = sound_list[sound_key][0]
    return SOUNDS_DIR / filename

  def _sound_duration(self, sound_key: int) -> float:
    if sound_key not in self._sound_durations:
      try:
        size = max(0, self._sound_path(sound_key).stat().st_size - 44)
        self._sound_durations[sound_key] = size / 96000.0
      except OSError:
        self._sound_durations[sound_key] = 0.5
    return self._sound_durations[sound_key]

  def _play_alert(self, sound_key: int, *, looping: bool, critical: bool, now: float) -> None:
    path = self._sound_path(sound_key)
    prio = PRIO_CRITICAL if critical else PRIO_ALERT
    vol = self.ramp_start_volume if critical else AUTO_VOLUME
    sid = self.audio.play_wav(str(path), prio=prio, shape=SHAPE_CHIME, looping=looping, volume=vol)
    self.alert_stream_id = sid
    self.alert_started_at = now
    self.alert_duration = self._sound_duration(sound_key)
    self.last_ramp_vol = vol if critical else -1.0

  def update_alert(self, new_alert: int, now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    played_once = (self.current_alert == AudibleAlert.none or
                   now - self.alert_started_at >= self.alert_duration)

    if new_alert == AudibleAlert.none and self.current_alert != AudibleAlert.none:
      is_looping = sound_list[self.current_alert][1] is None
      if is_looping:
        self.audio.stop(self.alert_stream_id, finish_loop=played_once)
        self.current_alert = AudibleAlert.none
        self.current_sound = AudibleAlert.none
        self.alert_stream_id = 0
        return
      if not played_once:
        return
      self.current_alert = AudibleAlert.none
      self.current_sound = AudibleAlert.none
      self.alert_stream_id = 0
      return

    if self.current_alert != new_alert and (new_alert != AudibleAlert.none or played_once):
      critical = new_alert in critical_max_sounds
      if critical:
        self.ramp_start_volume = self.audio.get_auto_volume()
        self.ramp_start_time = now
      self.current_alert = new_alert
      self.current_sound = new_alert
      if new_alert != AudibleAlert.none:
        looping = sound_list[new_alert][1] is None
        self._play_alert(new_alert, looping=looping, critical=critical, now=now)

  def get_audible_alert(self, sm, now: float) -> None:
    if sm.seen['deviceState'] and not sm['deviceState'].started:
      self.update_alert(AudibleAlert.none, now)
      self.selfdrive_timeout_alert = False
      return
    if sm.updated['selfdriveState']:
      new_alert = sm['selfdriveState'].alertSound.raw
      if self.current_alert == AudibleAlert.prompt and new_alert == AudibleAlert.none:
        if now - self.alert_started_at < self.alert_duration:
          return
      self.update_alert(new_alert, now)
    elif check_selfdrive_timeout_alert(sm):
      self.update_alert(AudibleAlert.warningImmediateSystem, now)
      self.selfdrive_timeout_alert = True
    elif self.selfdrive_timeout_alert:
      self.update_alert(AudibleAlert.none, now)
      self.selfdrive_timeout_alert = False

  def step(self, sm, now: float) -> None:
    self.get_audible_alert(sm, now)

    # Clear one-shot alert state once its clip has finished playing in audiod.
    if (self.current_alert != AudibleAlert.none and
        sound_list[self.current_alert][1] is not None and
        now - self.alert_started_at >= self.alert_duration):
      self.current_alert = AudibleAlert.none
      self.current_sound = AudibleAlert.none
      self.alert_stream_id = 0

    onroad = sm['deviceState'].started if sm.seen['deviceState'] else not self.params.get_bool("IsOffroad")
    state = (sm['selfdriveState']
             if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] and now - sm.recv_time['selfdriveState'] < 1.0
             else None)
    voice_critical = (self.current_alert in critical_max_sounds or
                      (onroad and state is not None and state.alertStatus == log.SelfdriveState.AlertStatus.critical))
    self.voice.update(state, onroad, voice_critical, now)

    if sm.updated['modelV2']:
      lane_state = sm['modelV2'].meta.laneChangeState if sm.valid['modelV2'] else log.LaneChangeState.off
      rising_start = (lane_state == log.LaneChangeState.laneChangeStarting and
                      self.prev_lane_change_state != log.LaneChangeState.laneChangeStarting)
      self.prev_lane_change_state = lane_state
      sd_state = sm['selfdriveState'] if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] else None
      if (rising_start and sd_state is not None and sd_state.active and
          sd_state.alertStatus == log.SelfdriveState.AlertStatus.normal and
          self.current_alert == AudibleAlert.none and not self.voice.playing(now)):
        self.update_alert(AudibleAlert.prompt, now)

    if self.current_alert in critical_max_sounds:
      elapsed = max(0.0, now - self.ramp_start_time)
      frac = min(1.0, elapsed / ALERT_RAMP_TIME) if ALERT_RAMP_TIME > 0 else 1.0
      ramp_vol = self.ramp_start_volume + frac * (MAX_VOLUME - self.ramp_start_volume)
      max_sound = critical_max_sounds[self.current_alert]
      if elapsed >= ALERT_MAX_TIME and self.current_sound != max_sound:
        self.current_sound = max_sound
        self.ramp_start_volume = max(self.ramp_start_volume, ramp_vol)
        self._play_alert(max_sound, looping=True, critical=True, now=now)
      elif abs(ramp_vol - self.last_ramp_vol) >= 0.02:
        self.audio.set_volume(self.alert_stream_id, ramp_vol)
        self.last_ramp_vol = ramp_vol

  def soundd_thread(self) -> None:
    sm = messaging.SubMaster(['selfdriveState', 'deviceState', 'modelV2'])
    rk = Ratekeeper(20)
    cloudlog.info(f"soundd client started (audiod={self.audio.path})")
    try:
      while True:
        sm.update(0)
        self.step(sm, time.monotonic())
        rk.keep_time()
    finally:
      if self.alert_stream_id != 0:
        self.audio.stop(self.alert_stream_id)
      if self.voice.active_stream_id != 0:
        self.audio.stop(self.voice.active_stream_id)
      self.audio.close()


def main() -> None:
  Soundd().soundd_thread()


if __name__ == "__main__":
  main()
