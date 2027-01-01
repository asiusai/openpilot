import math
import time

import numpy as np

from openpilot.cereal import log, messaging
from openpilot.common.hardware import HARDWARE
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.pairing_speech import PairingSpeech
from openpilot.selfdrive.ui.soundd import (
  ALERT_MAX_TIME,
  ALERT_RAMP_TIME,
  AudibleAlert,
  DB_SCALE,
  MAX_VOLUME,
  MIN_VOLUME,
  Soundd as UpstreamSoundd,
  critical_max_sounds,
  sound_list,
)
from openpilot.selfdrive.ui.voice_alerts import VoiceAlerts
from openpilot.selfdrive.v0.sound_shaping import shape_v0_sound, shape_v0_speech
from openpilot.system import micd

# Match comma four micd road loudness (v0 DFSDM FOSR=50 vs c4 FOSR=55, -3.3 dB)
# and keep quiet-cabin alerts audible on the open-back 16x9 mm speaker (~4-7 dB quieter than c4).
AMBIENT_DB = 19
VOLUME_BASE = 5
OFFROAD_SPEECH_VOLUME = 0.8
SOUND_FEEDBACK_HOLD_TIME = 0.4  # seconds after playback before resuming micd SPL tracking


class Soundd(UpstreamSoundd):
  def __init__(self):
    super().__init__()
    self.params = Params()
    speech_transform = shape_v0_speech if HARDWARE.get_device_type() == "v0" else None
    self.voice = VoiceAlerts(self.params, transform=speech_transform)
    self.pairing_speech = PairingSpeech(transform=speech_transform)
    self.voice_critical = False
    self.offroad_speech = False
    self.last_sound_time = -math.inf
    self.prev_lane_change_state = log.LaneChangeState.off

  def load_sounds(self):
    super().load_sounds()
    if HARDWARE.get_device_type() == "v0":
      shaped: dict[str, np.ndarray] = {}
      for sound, (filename, _, _) in sound_list.items():
        if filename not in shaped:
          shaped[filename] = shape_v0_sound(self.loaded_sounds[sound])
        self.loaded_sounds[sound] = shaped[filename]

  def get_sound_data(self, frames):
    base = super().get_sound_data(frames)
    critical = self.voice_critical or self.current_alert in critical_max_sounds
    voice_volume = OFFROAD_SPEECH_VOLUME if self.offroad_speech else self.current_volume
    mixed = self.voice.mix(base, voice_volume, critical)
    return self.pairing_speech.mix(mixed, voice_volume, critical)

  def callback(self, data_out: np.ndarray, frames: int, time, status) -> None:
    if status:
      cloudlog.warning(f"soundd stream over/underflow: {status}")
    if self.current_alert == AudibleAlert.none and not self.voice.playing and not self.pairing_speech.playing:
      data_out[:frames, 0] = 0.0
      return
    data_out[:frames, 0] = self.get_sound_data(frames)

  def get_audible_alert(self, sm):
    if sm.seen['deviceState'] and not sm['deviceState'].started:
      self.update_alert(AudibleAlert.none)
      self.selfdrive_timeout_alert = False
      return
    if sm.updated['selfdriveState'] and self.current_alert == AudibleAlert.prompt:
      new_alert = sm['selfdriveState'].alertSound.raw
      if new_alert == AudibleAlert.none and self.current_sound_frame < len(self.loaded_sounds[self.current_sound]):
        return
    super().get_audible_alert(sm)

  def calculate_volume(self, weighted_db):
    volume = ((weighted_db - AMBIENT_DB) / DB_SCALE) * (MAX_VOLUME - MIN_VOLUME) + MIN_VOLUME
    return math.pow(VOLUME_BASE, (np.clip(volume, MIN_VOLUME, MAX_VOLUME) - 1))

  def update_volume(self, weighted_db: float, now: float) -> None:
    playing = self.current_alert != AudibleAlert.none or self.voice.playing or self.pairing_speech.playing
    if playing:
      self.last_sound_time = now
      return
    if now - self.last_sound_time < SOUND_FEEDBACK_HOLD_TIME:
      return
    self.spl_filter_weighted.update(weighted_db)
    self.current_volume = self.calculate_volume(float(self.spl_filter_weighted.x))

  def soundd_thread(self):
    # sounddevice must be imported after forking processes
    import sounddevice as sd
    micd.patch_sounddevice(sd)

    sm = messaging.SubMaster(['selfdriveState', 'soundPressure', 'deviceState', 'modelV2'])

    with self.get_stream(sd) as stream:
      rk = Ratekeeper(20)

      cloudlog.info(f"soundd stream started: {stream.samplerate=} {stream.channels=} {stream.dtype=} {stream.device=}, {stream.blocksize=}")
      while True:
        sm.update(0)

        now = time.monotonic()
        # freeze SPL filter and volume during alerts and their acoustic/FFT tail to avoid mic feedback
        if self.current_alert != AudibleAlert.none or self.voice.playing or self.pairing_speech.playing:
          self.last_sound_time = now
        if sm.updated['soundPressure']:
          self.update_volume(float(sm["soundPressure"].soundPressureWeightedDb), now)

        self.get_audible_alert(sm)
        onroad = sm['deviceState'].started if sm.seen['deviceState'] else not self.params.get_bool("IsOffroad")
        self.offroad_speech = not onroad
        state = sm['selfdriveState'] if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] and now - sm.recv_time['selfdriveState'] < 1. else None
        self.voice_critical = (self.current_alert in critical_max_sounds or
                               (onroad and state is not None and state.alertStatus == log.SelfdriveState.AlertStatus.critical))
        self.voice.update(state, onroad, self.voice_critical, now)
        self.pairing_speech.update(onroad, self.voice_critical, now)

        if sm.updated['modelV2']:
          lane_state = sm['modelV2'].meta.laneChangeState if sm.valid['modelV2'] else log.LaneChangeState.off
          rising_start = lane_state == log.LaneChangeState.laneChangeStarting and self.prev_lane_change_state != log.LaneChangeState.laneChangeStarting
          self.prev_lane_change_state = lane_state
          selfdrive_state = sm['selfdriveState'] if sm.seen['selfdriveState'] and sm.valid['selfdriveState'] else None
          if (rising_start and selfdrive_state is not None and selfdrive_state.active and
              selfdrive_state.alertStatus == log.SelfdriveState.AlertStatus.normal and self.current_alert == AudibleAlert.none and
              not self.voice.playing and not self.pairing_speech.playing):
            self.update_alert(AudibleAlert.prompt)

        if self.current_alert in critical_max_sounds:
          elapsed = max(0., now - self.ramp_start_time)
          ramp_vol = float(np.interp(elapsed, [0, ALERT_RAMP_TIME], [self.ramp_start_volume, MAX_VOLUME]))
          self.current_volume = max(self.current_volume, ramp_vol)
          max_sound = critical_max_sounds[self.current_alert]
          if elapsed >= ALERT_MAX_TIME and self.current_sound != max_sound:
            self.current_sound = max_sound
            self.current_sound_frame = 0

        rk.keep_time()

        assert stream.active


def main():
  s = Soundd()
  s.soundd_thread()


if __name__ == "__main__":
  main()
