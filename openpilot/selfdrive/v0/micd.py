"""Asius v0 microphone daemon with an 8 kHz A-weighted bandwidth."""
from functools import cache
import threading

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import retry

RATE = 10
SAMPLE_RATE = 48000
FFT_SAMPLES = 4800
SAMPLE_BUFFER = 2400
REFERENCE_SPL = 2e-5
_HANNING = np.hanning(FFT_SAMPLES)


def patch_sounddevice(sd):
  def sounddevice_array(buffer, channels, dtype):
    return np.frombuffer(buffer, dtype=dtype).reshape(-1, channels)
  sd._array = sounddevice_array


@cache
def get_a_weighting_filter() -> np.ndarray:
  freqs = np.fft.rfftfreq(FFT_SAMPLES, d=1 / SAMPLE_RATE)
  squared = freqs * freqs
  weighting = (12194 ** 2 * squared ** 2 /
               ((squared + 20.6 ** 2) * (squared + 12194 ** 2) *
                np.sqrt((squared + 107.7 ** 2) * (squared + 737.9 ** 2))))
  weighting[freqs > 8000] = 0
  return weighting / np.max(weighting)


def calculate_spl(measurements: np.ndarray) -> tuple[float, float]:
  pressure = float(np.sqrt(np.mean(measurements ** 2)))
  level = 20 * np.log10(pressure / REFERENCE_SPL) if pressure > 0 else 0
  return pressure, float(level)


def weighted_spl(measurements: np.ndarray) -> tuple[float, float]:
  spectrum = np.fft.rfft(measurements * _HANNING) * get_a_weighting_filter()
  power = np.abs(spectrum) ** 2
  if FFT_SAMPLES % 2:
    energy = power[0] + 2 * np.sum(power[1:])
  else:
    energy = power[0] + power[-1] + 2 * np.sum(power[1:-1])
  pressure = float(np.sqrt(energy / (FFT_SAMPLES * FFT_SAMPLES)))
  level = 20 * np.log10(pressure / REFERENCE_SPL) if pressure > 0 else 0
  return pressure, float(level)


class Mic:
  def __init__(self):
    self.rk = Ratekeeper(RATE)
    self.pm = messaging.PubMaster(["soundPressure", "rawAudioData"])
    self.measurements = np.empty(0)
    self.sound_pressure = 0.0
    self.sound_pressure_weighted = 0.0
    self.sound_pressure_level_weighted = 0.0
    self.lock = threading.Lock()

  def update(self):
    with self.lock:
      sound_pressure = self.sound_pressure
      weighted = self.sound_pressure_weighted
      weighted_db = self.sound_pressure_level_weighted
    msg = messaging.new_message("soundPressure", valid=True)
    msg.soundPressure.soundPressure = float(sound_pressure)
    msg.soundPressure.soundPressureWeighted = float(weighted)
    msg.soundPressure.soundPressureWeightedDb = float(weighted_db)
    self.pm.send("soundPressure", msg)
    self.rk.keep_time()

  def callback(self, indata, frames, time, status):
    msg = messaging.new_message("rawAudioData", valid=True)
    msg.rawAudioData.data = (indata[:, 0] * 32767).astype(np.int16).tobytes()
    msg.rawAudioData.sampleRate = SAMPLE_RATE
    self.pm.send("rawAudioData", msg)
    with self.lock:
      self.measurements = np.concatenate((self.measurements, indata[:, 0]))
      while self.measurements.size >= FFT_SAMPLES:
        measurements = self.measurements[:FFT_SAMPLES]
        self.sound_pressure, _ = calculate_spl(measurements)
        self.sound_pressure_weighted, self.sound_pressure_level_weighted = weighted_spl(measurements)
        self.measurements = self.measurements[FFT_SAMPLES:]

  @retry(attempts=10, delay=3)
  def get_stream(self, sd):
    sd._terminate()
    sd._initialize()
    return sd.InputStream(channels=1, samplerate=SAMPLE_RATE, callback=self.callback, blocksize=SAMPLE_BUFFER)

  def micd_thread(self):
    import sounddevice as sd
    patch_sounddevice(sd)
    with self.get_stream(sd) as stream:
      cloudlog.info(f"micd stream started: {stream.samplerate=} {stream.channels=} {stream.dtype=} {stream.device=}, {stream.blocksize=}")
      while True:
        self.update()


def main():
  Mic().micd_thread()


if __name__ == "__main__":
  main()
