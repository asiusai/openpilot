import math
import numpy as np
import time
import wave


from openpilot.cereal import log, messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import Ratekeeper
from openpilot.common.utils import retry
from openpilot.common.swaglog import cloudlog

from openpilot.system import micd
from openpilot.common.hardware import HARDWARE
from openpilot.common.params import Params
from openpilot.selfdrive.ui.voice_alerts import VoiceAlerts
from openpilot.selfdrive.ui.pairing_speech import PairingSpeech

SAMPLE_RATE = 48000
SAMPLE_BUFFER = 4096 # (approx 100ms)
MAX_VOLUME = 1.0
MIN_VOLUME = 0.1
OFFROAD_SPEECH_VOLUME = 0.8
ALERT_RAMP_TIME = 4 # seconds to ramp critical alerts to max volume
ALERT_MAX_TIME = 8 # seconds before critical alerts switch to the max sound
SOUND_FEEDBACK_HOLD_TIME = 0.4 # seconds after playback before resuming micd SPL tracking
SELFDRIVE_STATE_TIMEOUT = 5 # 5 seconds
FILTER_DT = 1. / (micd.SAMPLE_RATE / micd.FFT_SAMPLES)

AMBIENT_DB = 22 # DB where MIN_VOLUME is applied
DB_SCALE = 30 # AMBIENT_DB + DB_SCALE is where MAX_VOLUME is applied

VOLUME_BASE = 20
if HARDWARE.get_device_type() == "tizi":
  AMBIENT_DB = 30
  VOLUME_BASE = 10
elif HARDWARE.get_device_type() == "v0":
  # Match comma four micd road loudness (v0 DFSDM FOSR=50 vs c4 FOSR=55, -3.3 dB)
  # and keep quiet-cabin alerts audible on the open-back 16x9 mm speaker (~4-7 dB quieter than c4).
  AMBIENT_DB = 19
  VOLUME_BASE = 5

V0_HPF_HZ = 800.0
V0_PRESENCE_HZ = 1450.0
V0_PRESENCE_DB = 4.0
V0_PRESENCE_Q = 0.9
V0_CHIME_DRIVE = 2.5
V0_CHIME_KNEE = 0.55
V0_CHIME_PEAK = 0.95
V0_SPEECH_PEAK = 0.85
V0_ENV_SIGMA_S = 0.008


def _biquad_fft(samples: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
  n = len(samples)
  nfft = 1 << int(math.ceil(math.log2(n + 2048)))
  w = 2.0 * np.pi * np.fft.rfftfreq(nfft)
  z1 = np.exp(-1j * w)
  z2 = z1 * z1
  h = (b[0] + b[1] * z1 + b[2] * z2) / (1.0 + a[1] * z1 + a[2] * z2)
  return np.fft.irfft(np.fft.rfft(samples.astype(np.float64), n=nfft) * h, n=nfft)[:n]


def _v0_highpass(samples: np.ndarray) -> np.ndarray:
  # Protect the 16x9 mm v0 micro-speaker below its ~850 Hz resonance where >0.45 amplitude pops.
  w0 = 2.0 * math.pi * V0_HPF_HZ / SAMPLE_RATE
  cw, sw = math.cos(w0), math.sin(w0)
  alpha = sw / math.sqrt(2.0)
  a0 = 1.0 + alpha
  return _biquad_fft(
    samples,
    ((1.0 + cw) / (2.0 * a0), -(1.0 + cw) / a0, (1.0 + cw) / (2.0 * a0)),
    (1.0, -2.0 * cw / a0, (1.0 - alpha) / a0),
  )


def shape_v0_speech(samples: np.ndarray) -> np.ndarray:
  y = _v0_highpass(samples)
  peak = float(np.max(np.abs(y))) if len(y) else 0.0
  if peak > V0_SPEECH_PEAK:
    y *= V0_SPEECH_PEAK / peak
  return np.clip(y, -V0_SPEECH_PEAK, V0_SPEECH_PEAK).astype(np.float32)


def shape_v0_sound(samples: np.ndarray) -> np.ndarray:
  # Keep pure high-frequency sirens untouched (0% energy below 850 Hz) at full loudness.
  x = samples.astype(np.float64)
  spec = np.abs(np.fft.rfft(x)) ** 2
  freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
  low_frac = float(np.sum(spec[freqs < V0_HPF_HZ])) / (float(np.sum(spec)) + 1e-12)
  if low_frac < 0.01:
    return np.clip(samples, -0.99, 0.99).astype(np.float32)

  # Protect the 16x9 mm v0 micro-speaker below its ~850 Hz resonance and lift its clean 1-2 kHz band.
  y = _v0_highpass(x)

  amp = 10.0 ** (V0_PRESENCE_DB / 40.0)
  wp = 2.0 * math.pi * V0_PRESENCE_HZ / SAMPLE_RATE
  cwp, swp = math.cos(wp), math.sin(wp)
  alphap = swp / (2.0 * V0_PRESENCE_Q)
  ap0 = 1.0 + alphap / amp
  y = _biquad_fft(
    y,
    ((1.0 + alphap * amp) / ap0, -2.0 * cwp / ap0, (1.0 - alphap * amp) / ap0),
    (1.0, -2.0 * cwp / ap0, (1.0 - alphap / amp) / ap0),
  )

  # Smooth Hilbert analytic envelope leveling raises chime RMS cleanly without carrier ripple.
  y *= V0_CHIME_DRIVE
  n = len(y)
  nfft = 1 << int(math.ceil(math.log2(n + 4096)))
  h = np.zeros(nfft, dtype=np.float64)
  h[0] = 1.0
  h[nfft // 2] = 1.0
  h[1:nfft // 2] = 2.0
  env = np.abs(np.fft.ifft(np.fft.fft(y, n=nfft) * h))[:n]
  w_env = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE)
  env_s = np.fft.irfft(np.fft.rfft(env, n=nfft) * np.exp(-0.5 * (w_env * V0_ENV_SIGMA_S) ** 2), n=nfft)[:n]
  over = np.maximum(env_s - V0_CHIME_KNEE, 0.0)
  target = V0_CHIME_KNEE + (V0_CHIME_PEAK - V0_CHIME_KNEE) * np.tanh(over / (V0_CHIME_PEAK - V0_CHIME_KNEE))
  y *= np.where(env_s > V0_CHIME_KNEE, target / np.maximum(env_s, 1e-6), 1.0)
  peak = float(np.max(np.abs(y)))
  if peak > V0_CHIME_PEAK:
    y *= V0_CHIME_PEAK / peak

  return np.clip(y, -0.99, 0.99).astype(np.float32)

AudibleAlert = log.SelfdriveState.AudibleAlert
# internal sound keys, not AudibleAlerts
CRITICAL_MAX = -1
DM_CRITICAL_MAX = -2


sound_list: dict[int, tuple[str, int | None, float]] = {
  # AudibleAlert, file name, play count (none for infinite)
  AudibleAlert.engage: ("engage.wav", 1, MAX_VOLUME),
  AudibleAlert.disengage: ("disengage.wav", 1, MAX_VOLUME),
  AudibleAlert.refuse: ("refuse.wav", 1, MAX_VOLUME),

  AudibleAlert.prompt: ("warning.wav", 1, MAX_VOLUME),
  AudibleAlert.promptRepeat: ("warning.wav", None, MAX_VOLUME),
  AudibleAlert.promptDistracted: ("dm_warning.wav", None, MAX_VOLUME),

  AudibleAlert.preAlert: ("pre_alert.wav", 1, MAX_VOLUME),

  AudibleAlert.warningSoft: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateSystem: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateUser: ("dm_critical.wav", None, MAX_VOLUME),
  CRITICAL_MAX: ("critical_max.wav", None, MAX_VOLUME),
  DM_CRITICAL_MAX: ("dm_critical_max.wav", None, MAX_VOLUME),
}

# critical alerts ramp up in volume, then switch to their max sound
critical_max_sounds = {
  AudibleAlert.warningSoft: CRITICAL_MAX,
  AudibleAlert.warningImmediateSystem: CRITICAL_MAX,
  AudibleAlert.warningImmediateUser: DM_CRITICAL_MAX,
}

def check_selfdrive_timeout_alert(sm):
  ss_missing = time.monotonic() - sm.recv_time['selfdriveState']

  if ss_missing > SELFDRIVE_STATE_TIMEOUT:
    if sm['selfdriveState'].enabled and (ss_missing - SELFDRIVE_STATE_TIMEOUT) < 10:
      return True

  return False


class Soundd:
  def __init__(self):
    self.load_sounds()
    self.params = Params()
    speech_transform = shape_v0_speech if HARDWARE.get_device_type() == "v0" else None
    self.voice = VoiceAlerts(self.params, transform=speech_transform)
    self.pairing_speech = PairingSpeech(transform=speech_transform)
    self.voice_critical = False

    self.current_alert = AudibleAlert.none
    self.current_sound = AudibleAlert.none
    self.current_volume = MIN_VOLUME
    self.offroad_speech = False
    self.current_sound_frame = 0

    self.ramp_start_volume = MIN_VOLUME
    self.ramp_start_time = 0.

    self.selfdrive_timeout_alert = False
    self.pending_stop = False
    self.last_sound_time = -math.inf

    self.spl_filter_weighted = FirstOrderFilter(0, 2.5, FILTER_DT, initialized=False)

  def load_sounds(self):
    self.loaded_sounds: dict[int, np.ndarray] = {}

    # Load all sounds
    for sound in sound_list:
      filename, _, _ = sound_list[sound]

      with wave.open(BASEDIR + "/openpilot/selfdrive/assets/sounds/" + filename, 'r') as wavefile:
        assert wavefile.getnchannels() == 1
        assert wavefile.getsampwidth() == 2
        assert wavefile.getframerate() == SAMPLE_RATE

        length = wavefile.getnframes()
        samples = np.frombuffer(wavefile.readframes(length), dtype=np.int16).astype(np.float32) / (2**16/2)
        if HARDWARE.get_device_type() == "v0":
          samples = shape_v0_sound(samples)
        self.loaded_sounds[sound] = samples

  def get_sound_data(self, frames): # get "frames" worth of data from the current alert sound, looping when required

    ret = np.zeros(frames, dtype=np.float32)

    if self.current_alert != AudibleAlert.none:
      num_loops = sound_list[self.current_alert][1]
      sound_data = self.loaded_sounds[self.current_sound]
      written_frames = 0

      current_sound_frame = self.current_sound_frame % len(sound_data)
      loops = self.current_sound_frame // len(sound_data)

      while written_frames < frames and (num_loops is None or loops < num_loops):
        available_frames = sound_data.shape[0] - current_sound_frame
        frames_to_write = min(available_frames, frames - written_frames)
        ret[written_frames:written_frames+frames_to_write] = sound_data[current_sound_frame:current_sound_frame+frames_to_write]
        written_frames += frames_to_write
        self.current_sound_frame += frames_to_write
        current_sound_frame = self.current_sound_frame % len(sound_data)
        loops = self.current_sound_frame // len(sound_data)
        if self.pending_stop and current_sound_frame == 0:
          self.current_alert = AudibleAlert.none
          self.pending_stop = False
          break

    critical = self.voice_critical or self.current_alert in critical_max_sounds
    voice_volume = OFFROAD_SPEECH_VOLUME if self.offroad_speech else self.current_volume
    mixed = self.voice.mix(ret * self.current_volume, voice_volume, critical)
    return self.pairing_speech.mix(mixed, voice_volume, critical)

  def callback(self, data_out: np.ndarray, frames: int, time, status) -> None:
    if status:
      cloudlog.warning(f"soundd stream over/underflow: {status}")
    data_out[:frames, 0] = self.get_sound_data(frames)

  def update_alert(self, new_alert):
    current_alert_played_once = self.current_alert == AudibleAlert.none or self.current_sound_frame >= len(self.loaded_sounds[self.current_sound])
    # let looping sounds finish the current loop instead of cutting off mid tone
    if new_alert == AudibleAlert.none and self.current_alert != AudibleAlert.none and sound_list[self.current_alert][1] is None:
      if current_alert_played_once:
        self.pending_stop = True
      else:
        self.current_alert = AudibleAlert.none
        self.current_sound_frame = 0
      return
    self.pending_stop = False
    if self.current_alert != new_alert and (new_alert != AudibleAlert.none or current_alert_played_once):
      if new_alert in critical_max_sounds:
        self.ramp_start_volume = self.current_volume
        self.ramp_start_time = time.monotonic()
      self.current_alert = new_alert
      self.current_sound = new_alert
      self.current_sound_frame = 0

  def get_audible_alert(self, sm):
    if sm.seen['deviceState'] and not sm['deviceState'].started:
      self.update_alert(AudibleAlert.none)
      self.selfdrive_timeout_alert = False
      return
    if sm.updated['selfdriveState']:
      new_alert = sm['selfdriveState'].alertSound.raw
      self.update_alert(new_alert)
    elif check_selfdrive_timeout_alert(sm):
      self.update_alert(AudibleAlert.warningImmediateSystem)
      self.selfdrive_timeout_alert = True
    elif self.selfdrive_timeout_alert:
      self.update_alert(AudibleAlert.none)
      self.selfdrive_timeout_alert = False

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

  @retry(attempts=10, delay=3)
  def get_stream(self, sd):
    # reload sounddevice to reinitialize portaudio
    sd._terminate()
    sd._initialize()
    return sd.OutputStream(channels=1, samplerate=SAMPLE_RATE, callback=self.callback, blocksize=SAMPLE_BUFFER)

  def soundd_thread(self):
    # sounddevice must be imported after forking processes
    import sounddevice as sd
    micd.patch_sounddevice(sd)

    sm = messaging.SubMaster(['selfdriveState', 'soundPressure', 'deviceState'])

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

        if self.current_alert in critical_max_sounds:
          elapsed = time.monotonic() - self.ramp_start_time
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
