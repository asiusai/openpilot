"""Asius v0 alert and voice sound service over standard Linux ALSA (`default` dmix)."""
import json
import math
import threading
import time
import wave
from pathlib import Path

import numpy as np

from openpilot.cereal import log, messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.soundd import (
  ALERT_MAX_TIME,
  ALERT_RAMP_TIME,
  AudibleAlert,
  DB_SCALE,
  FILTER_DT,
  MAX_VOLUME,
  MIN_VOLUME,
  SAMPLE_RATE,
  check_selfdrive_timeout_alert,
  critical_max_sounds,
  sound_list,
)
from openpilot.selfdrive.v0.alsa_pcm import AlsaPcm
from openpilot.selfdrive.v0.sound_shaping import shape_v0_sound, shape_v0_speech

# Match comma four micd road loudness (v0 DFSDM FOSR=50 vs c4 FOSR=55, -3.3 dB)
# and keep quiet-cabin alerts audible on the open-back 16x9 mm speaker (~4-7 dB quieter than c4).
AMBIENT_DB = 19
VOLUME_BASE = 5
OFFROAD_SPEECH_VOLUME = 0.8
SOUND_FEEDBACK_HOLD_TIME = 0.4  # seconds after playback before resuming micd SPL tracking

CHUNK_FRAMES = 1920  # 40 ms @ 48 kHz
IDLE_CLOSE_SECONDS = 0.4  # release ALSA PCM promptly so ADSP / LPASS clocks sleep at idle
ALSA_DEVICE = "default"

SOUNDS_DIR = Path(BASEDIR) / "openpilot/selfdrive/assets/sounds"
VOICE_DIR = SOUNDS_DIR / "voice"
MESSAGES = json.loads((VOICE_DIR / "messages.json").read_text())
EVENT_VOICES = {event: key for key, item in MESSAGES.items() for event in item.get("events", ())}
NO_ENTRY_VOICES = {event: key for key, item in MESSAGES.items() for event in item.get("no_entry", ())}
OFFROAD_VOICES = {param: key for key, item in MESSAGES.items() for param in item.get("offroad", ())}
PROCESS_VOICES = {"modeld": "model_error", "camerad": "camera_error"}
RETRIGGER_SECONDS = 30.0
SPEECH_GAP_SECONDS = 2.0


def alert_voice(state) -> str | None:
  # Empty engagement/disengagement alerts must not speak their event's no-entry reason.
  if state is None or state.alertSize == 0:
    return None
  event, _, alert_type = state.alertType.partition("/")
  if alert_type in ("enable", "userDisable"):
    return None
  if alert_type == "noEntry" and event in NO_ENTRY_VOICES:
    return NO_ENTRY_VOICES[event]
  if event == "processNotRunning":
    for process in state.alertText2.split(", "):
      if process in PROCESS_VOICES:
        return PROCESS_VOICES[process]
  return EVENT_VOICES.get(event)


def _load_wav_f32(path: Path) -> np.ndarray:
  with wave.open(str(path), "r") as wf:
    assert wf.getnchannels() == 1
    assert wf.getsampwidth() == 2
    assert wf.getframerate() == SAMPLE_RATE
    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
  return raw.astype(np.float32) / 32768.0


def _mono_f32_to_stereo_i16(mono: np.ndarray) -> np.ndarray:
  clamped = np.clip(mono, -1.0, 1.0)
  i16 = (clamped * 32767.0).astype(np.int16)
  stereo = np.empty((i16.shape[0], 2), dtype=np.int16)
  stereo[:, 0] = i16
  stereo[:, 1] = i16
  return stereo


class Soundd:
  def __init__(self, device: str = ALSA_DEVICE) -> None:
    self.device = device
    self.params = Params()
    self.loaded_sounds: dict[int, np.ndarray] = {}
    self._voice_cache: dict[str, np.ndarray] = {}
    self._load_sounds()

    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._stop_worker = False

    # Alert playback state (guarded by self._lock)
    self.current_alert = AudibleAlert.none
    self.current_sound = AudibleAlert.none
    self.current_sound_frame = 0
    self.pending_stop = False

    # Voice playback state (guarded by self._lock)
    self._voice_clip: np.ndarray | None = None
    self._voice_frame = 0
    self._voice_volume = OFFROAD_SPEECH_VOLUME

    # Volume & SPL tracking
    self.current_volume = MIN_VOLUME
    self.ramp_start_volume = MIN_VOLUME
    self.ramp_start_time = 0.0
    self.spl_filter_weighted = FirstOrderFilter(0, 2.5, FILTER_DT, initialized=False)
    self.last_sound_time = -math.inf

    # Voice scheduler state
    self.voice_enabled = False
    self.voice_next_poll = 0.0
    self.voice_offroad: list[str] = []
    self.voice_announced: set[str] = set()
    self.voice_last_played: dict[str, float] = {}
    self.voice_next_speech = 0.0

    self.selfdrive_timeout_alert = False
    self.prev_lane_change_state = log.LaneChangeState.off

  def _load_sounds(self) -> None:
    shaped: dict[str, np.ndarray] = {}
    for sound, (filename, _, _) in sound_list.items():
      if filename not in shaped:
        shaped[filename] = shape_v0_sound(_load_wav_f32(SOUNDS_DIR / filename))
      self.loaded_sounds[sound] = shaped[filename]

  def _load_voice(self, key: str) -> np.ndarray | None:
    clip = self._voice_cache.get(key)
    if clip is not None:
      return clip
    path = VOICE_DIR / f"{key}.wav"
    if not path.is_file():
      return None
    clip = shape_v0_speech(_load_wav_f32(path))
    self._voice_cache[key] = clip
    return clip

  def calculate_volume(self, weighted_db: float) -> float:
    volume = ((weighted_db - AMBIENT_DB) / DB_SCALE) * (MAX_VOLUME - MIN_VOLUME) + MIN_VOLUME
    return math.pow(VOLUME_BASE, (float(np.clip(volume, MIN_VOLUME, MAX_VOLUME)) - 1.0))

  def _is_playing_locked(self) -> bool:
    return self.current_alert != AudibleAlert.none or self._voice_clip is not None

  def is_playing(self) -> bool:
    with self._lock:
      return self._is_playing_locked()

  def update_volume(self, weighted_db: float, now: float) -> None:
    with self._lock:
      if self._is_playing_locked():
        self.last_sound_time = now
        return
      if now - self.last_sound_time < SOUND_FEEDBACK_HOLD_TIME:
        return
      self.spl_filter_weighted.update(weighted_db)
      self.current_volume = self.calculate_volume(float(self.spl_filter_weighted.x))

  def update_alert(self, new_alert: int, now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    with self._lock:
      current_len = len(self.loaded_sounds[self.current_sound]) if self.current_sound in self.loaded_sounds else 0
      played_once = self.current_alert == AudibleAlert.none or self.current_sound_frame >= current_len

      # Let looping sounds finish the current loop instead of cutting off mid tone.
      if new_alert == AudibleAlert.none and self.current_alert != AudibleAlert.none and sound_list[self.current_alert][1] is None:
        if played_once:
          self.pending_stop = True
        else:
          self.current_alert = AudibleAlert.none
          self.current_sound = AudibleAlert.none
          self.current_sound_frame = 0
        return

      self.pending_stop = False
      if self.current_alert != new_alert and (new_alert != AudibleAlert.none or played_once):
        if new_alert in critical_max_sounds:
          self.ramp_start_volume = self.current_volume
          self.ramp_start_time = now
        self.current_alert = new_alert
        self.current_sound = new_alert
        self.current_sound_frame = 0
        if new_alert != AudibleAlert.none:
          self._cond.notify()

  def get_audible_alert(self, sm, now: float) -> None:
    if sm.seen['deviceState'] and not sm['deviceState'].started:
      self.update_alert(AudibleAlert.none, now)
      self.selfdrive_timeout_alert = False
      return
    if sm.updated['selfdriveState']:
      new_alert = sm['selfdriveState'].alertSound.raw
      with self._lock:
        if (self.current_alert == AudibleAlert.prompt and new_alert == AudibleAlert.none and
            self.current_sound in self.loaded_sounds and
            self.current_sound_frame < len(self.loaded_sounds[self.current_sound])):
          return
      self.update_alert(new_alert, now)
    elif check_selfdrive_timeout_alert(sm):
      self.update_alert(AudibleAlert.warningImmediateSystem, now)
      self.selfdrive_timeout_alert = True
    elif self.selfdrive_timeout_alert:
      self.update_alert(AudibleAlert.none, now)
      self.selfdrive_timeout_alert = False

  def _update_voice(self, state, onroad: bool, critical: bool, now: float) -> None:
    if now >= self.voice_next_poll:
      self.voice_enabled = self.params.get_bool("VoiceAlertsEnabled")
      self.voice_offroad = [key for param, key in OFFROAD_VOICES.items() if self.params.get(param)] if self.voice_enabled and not onroad else []
      self.voice_next_poll = now + 1.0

    key = alert_voice(state) if onroad else None
    active = [key] if key else ([] if onroad else self.voice_offroad)
    self.voice_announced.intersection_update(active)

    if not self.voice_enabled or critical:
      with self._lock:
        self._voice_clip = None
        self._voice_frame = 0
      return

    with self._lock:
      if self._voice_clip is not None:
        self._voice_volume = self.current_volume if onroad else OFFROAD_SPEECH_VOLUME
        return

    if now < self.voice_next_speech:
      return

    for candidate in active:
      if (candidate in MESSAGES and candidate not in self.voice_announced and
          now - self.voice_last_played.get(candidate, -RETRIGGER_SECONDS) >= RETRIGGER_SECONDS):
        clip = self._load_voice(candidate)
        if clip is None or len(clip) == 0:
          continue
        duration = len(clip) / float(SAMPLE_RATE)
        with self._lock:
          self._voice_clip = clip
          self._voice_frame = 0
          self._voice_volume = self.current_volume if onroad else OFFROAD_SPEECH_VOLUME
          self._cond.notify()
        self.voice_announced.add(candidate)
        self.voice_last_played[candidate] = now
        self.voice_next_speech = now + duration + SPEECH_GAP_SECONDS
        break

  def step(self, sm, now: float) -> None:
    if self.is_playing():
      self.last_sound_time = now
    if sm.updated['soundPressure']:
      self.update_volume(float(sm["soundPressure"].soundPressureWeightedDb), now)

    self.get_audible_alert(sm, now)

    onroad = sm['deviceState'].started if sm.seen['deviceState'] else not self.params.get_bool("IsOffroad")
    state = (sm['selfdriveState']
             if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] and now - sm.recv_time['selfdriveState'] < 1.0
             else None)
    with self._lock:
      cur_alert = self.current_alert
      voice_playing = self._voice_clip is not None
    voice_critical = (cur_alert in critical_max_sounds or
                      (onroad and state is not None and state.alertStatus == log.SelfdriveState.AlertStatus.critical))
    self._update_voice(state, onroad, voice_critical, now)

    if sm.updated['modelV2']:
      lane_state = sm['modelV2'].meta.laneChangeState if sm.valid['modelV2'] else log.LaneChangeState.off
      rising_start = (lane_state == log.LaneChangeState.laneChangeStarting and
                      self.prev_lane_change_state != log.LaneChangeState.laneChangeStarting)
      self.prev_lane_change_state = lane_state
      sd_state = sm['selfdriveState'] if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] else None
      if (rising_start and sd_state is not None and sd_state.active and
          sd_state.alertStatus == log.SelfdriveState.AlertStatus.normal and
          cur_alert == AudibleAlert.none and not voice_playing):
        self.update_alert(AudibleAlert.prompt, now)

    with self._lock:
      if self.current_alert in critical_max_sounds:
        elapsed = max(0.0, now - self.ramp_start_time)
        ramp_vol = float(np.interp(elapsed, [0.0, ALERT_RAMP_TIME], [self.ramp_start_volume, MAX_VOLUME]))
        self.current_volume = max(self.current_volume, ramp_vol)
        max_sound = critical_max_sounds[self.current_alert]
        if elapsed >= ALERT_MAX_TIME and self.current_sound != max_sound:
          self.current_sound = max_sound
          self.current_sound_frame = 0

  def _render_chunk_locked(self, frames: int) -> np.ndarray | None:
    if not self._is_playing_locked():
      return None

    out = np.zeros(frames, dtype=np.float32)

    if self.current_alert != AudibleAlert.none and self.current_sound in self.loaded_sounds:
      num_loops = sound_list[self.current_alert][1]
      sound_data = self.loaded_sounds[self.current_sound]
      sound_len = sound_data.shape[0]
      written = 0
      pos = self.current_sound_frame % sound_len
      loops = self.current_sound_frame // sound_len

      while written < frames and (num_loops is None or loops < num_loops):
        avail = sound_len - pos
        take = min(avail, frames - written)
        out[written:written + take] = sound_data[pos:pos + take]
        written += take
        self.current_sound_frame += take
        pos = self.current_sound_frame % sound_len
        loops = self.current_sound_frame // sound_len
        if self.pending_stop and pos == 0:
          self.current_alert = AudibleAlert.none
          self.current_sound = AudibleAlert.none
          self.current_sound_frame = 0
          self.pending_stop = False
          break

      if num_loops is not None and loops >= num_loops:
        self.current_alert = AudibleAlert.none
        self.current_sound = AudibleAlert.none
        self.current_sound_frame = 0
        self.pending_stop = False

      out *= self.current_volume

    if self._voice_clip is not None:
      clip = self._voice_clip
      rem = clip.shape[0] - self._voice_frame
      if rem > 0:
        take = min(rem, frames)
        out[:take] += clip[self._voice_frame:self._voice_frame + take] * self._voice_volume
        self._voice_frame += take
      if self._voice_frame >= clip.shape[0]:
        self._voice_clip = None
        self._voice_frame = 0

    return out

  def _playback_loop(self) -> None:
    pcm: AlsaPcm | None = None
    silent_since: float | None = None
    zeros = np.zeros((CHUNK_FRAMES, 2), dtype=np.int16)

    try:
      while True:
        with self._lock:
          if self._stop_worker:
            break
          chunk = self._render_chunk_locked(CHUNK_FRAMES)
          if chunk is None and pcm is None:
            self._cond.wait(timeout=0.5)
            continue

        if chunk is not None:
          silent_since = None
          if pcm is None:
            try:
              pcm = AlsaPcm(self.device, capture=False, rate=SAMPLE_RATE, channels=2, latency_us=80000)
            except OSError as e:
              cloudlog.warning(f"soundd ALSA open failed: {e}")
              time.sleep(0.2)
              continue
          try:
            pcm.write_stereo_i16(_mono_f32_to_stereo_i16(chunk))
          except OSError as e:
            cloudlog.warning(f"soundd ALSA write failed: {e}")
            pcm.close()
            pcm = None
            time.sleep(0.1)
        else:
          now = time.monotonic()
          if silent_since is None:
            silent_since = now
          if now - silent_since >= IDLE_CLOSE_SECONDS:
            if pcm is not None:
              try:
                pcm.drain()
              except OSError:
                pass
              pcm.close()
              pcm = None
            silent_since = None
          elif pcm is not None:
            try:
              pcm.write_stereo_i16(zeros)
            except OSError:
              pcm.close()
              pcm = None
              silent_since = None
    finally:
      if pcm is not None:
        try:
          pcm.drop()
        except OSError:
          pass
        pcm.close()

  def soundd_thread(self) -> None:
    sm = messaging.SubMaster(['selfdriveState', 'soundPressure', 'deviceState', 'modelV2'])
    worker = threading.Thread(target=self._playback_loop, name="soundd-alsa", daemon=True)
    worker.start()
    rk = Ratekeeper(20)
    cloudlog.info(f"soundd ALSA started (device={self.device}, on-demand PCM)")
    try:
      while True:
        sm.update(0)
        self.step(sm, time.monotonic())
        rk.keep_time()
    finally:
      with self._lock:
        self._stop_worker = True
        self._cond.notify_all()
      worker.join(timeout=2.0)


def main() -> None:
  Soundd().soundd_thread()


if __name__ == "__main__":
  main()
