"""Asius v0 microphone daemon capturing directly from ALSA `default` (`dsnoop` on hw:0,2)."""
from functools import cache
import signal
import time

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.v0.alsa_pcm import AlsaPcm

RATE = 10
SAMPLE_RATE = 48000
FFT_SAMPLES = 4800
SAMPLE_BUFFER = 2400  # 50 ms periods (20 Hz rawAudioData, 10 Hz soundPressure)
REFERENCE_SPL = 2e-5
_HANNING = np.hanning(FFT_SAMPLES).astype(np.float32)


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


def run(device: str = "default") -> None:
  done = False

  def stop_handler(_signum, _frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, stop_handler)
  signal.signal(signal.SIGTERM, stop_handler)

  pm = messaging.PubMaster(["soundPressure", "rawAudioData"])
  window = np.zeros(FFT_SAMPLES, dtype=np.float32)

  while not done:
    pcm: AlsaPcm | None = None
    try:
      pcm = AlsaPcm(device, capture=True, rate=SAMPLE_RATE, channels=2, latency_us=100000)
      cloudlog.info(f"micd ALSA capture started ({device}, {SAMPLE_RATE} Hz)")
      frame_idx = 0
      while not done:
        stereo = pcm.read_stereo_i16(SAMPLE_BUFFER)
        mono_i16 = np.ascontiguousarray(stereo[:, 0])
        raw_msg = messaging.new_message("rawAudioData", valid=True)
        raw_msg.rawAudioData.data = mono_i16.tobytes()
        raw_msg.rawAudioData.sampleRate = SAMPLE_RATE
        pm.send("rawAudioData", raw_msg)

        mono_f32 = mono_i16.astype(np.float32) * (1.0 / 32768.0)
        if frame_idx % 2 == 0:
          window[:SAMPLE_BUFFER] = mono_f32
        else:
          window[SAMPLE_BUFFER:] = mono_f32
          unw, _ = calculate_spl(window)
          weighted, weighted_db = weighted_spl(window)
          sp_msg = messaging.new_message("soundPressure", valid=True)
          sp_msg.soundPressure.soundPressure = float(unw)
          sp_msg.soundPressure.soundPressureWeighted = float(weighted)
          sp_msg.soundPressure.soundPressureWeightedDb = float(weighted_db)
          pm.send("soundPressure", sp_msg)
        frame_idx += 1
    except OSError:
      if not done:
        cloudlog.exception("micd ALSA capture error")
        time.sleep(1.0)
    finally:
      if pcm is not None:
        pcm.close()


def main() -> None:
  run()


if __name__ == "__main__":
  main()
