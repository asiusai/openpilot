from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.selfdrive.v0.micd import AudioRingBuffer, FFT_SAMPLES, REFERENCE_SPL, _HANNING, Mic, get_a_weighting_filter, weighted_spl


class TestMicd(unittest.TestCase):
  def test_rfft_parseval_matches_full_fft_ifft(self):
    rng = np.random.default_rng(42)
    filter_rfft = get_a_weighting_filter()
    filter_full = np.concatenate((filter_rfft, filter_rfft[-2:0:-1]))
    samples = rng.normal(0, 0.02, FFT_SAMPLES)

    legacy = np.abs(np.fft.ifft(np.fft.fft(samples * _HANNING) * filter_full))
    expected_pressure = float(np.sqrt(np.mean(legacy ** 2)))
    expected_db = 20 * np.log10(expected_pressure / REFERENCE_SPL)

    pressure, db = weighted_spl(samples)
    self.assertAlmostEqual(pressure, expected_pressure, places=14)
    self.assertAlmostEqual(db, expected_db, places=12)

  def test_ring_buffer_preserves_samples_across_wrap(self):
    ring = AudioRingBuffer(capacity=FFT_SAMPLES + 8)
    first = np.arange(FFT_SAMPLES, dtype=np.float64)
    second = np.arange(8, dtype=np.float64) + FFT_SAMPLES
    ring.write(first)
    ring.write(second)
    output = np.empty(FFT_SAMPLES, dtype=np.float64)
    self.assertTrue(ring.read_window(output))
    np.testing.assert_array_equal(output, first)
    tail = np.empty(8, dtype=np.float64)
    self.assertTrue(ring.read_window(tail))
    np.testing.assert_array_equal(tail, second)
    self.assertFalse(ring.read_window(output))

  def test_callback_buffers_samples_and_update_computes_unchanged_spl(self):
    rng = np.random.default_rng(7)
    samples = rng.normal(0, 0.02, FFT_SAMPLES).astype(np.float32)
    with patch("openpilot.selfdrive.v0.micd.Ratekeeper", return_value=SimpleNamespace(keep_time=Mock())), \
         patch("openpilot.selfdrive.v0.micd.messaging.PubMaster", return_value=Mock()):
      mic = Mic()
      self.assertEqual(mic.audio.samples.dtype, np.float32)
      self.assertFalse(hasattr(mic, "lock"))
      with patch("openpilot.selfdrive.v0.micd.messaging.new_message",
                 side_effect=lambda *args, **kwargs: SimpleNamespace(rawAudioData=SimpleNamespace(), soundPressure=SimpleNamespace())):
        with patch("openpilot.selfdrive.v0.micd.weighted_spl", wraps=weighted_spl) as weighted:
          mic.callback(samples[:2400, None], 2400, None, None)
          mic.callback(samples[2400:, None], 2400, None, None)
          weighted.assert_not_called()
          mic.update()
          weighted.assert_called_once()

    expected_pressure, expected_db = weighted_spl(samples)
    self.assertAlmostEqual(mic.sound_pressure_weighted, expected_pressure, places=14)
    self.assertAlmostEqual(mic.sound_pressure_level_weighted, expected_db, places=12)

  def test_callback_clips_out_of_range_samples_before_int16(self):
    sent = []
    with patch("openpilot.selfdrive.v0.micd.Ratekeeper", return_value=SimpleNamespace(keep_time=Mock())), \
         patch("openpilot.selfdrive.v0.micd.messaging.PubMaster", return_value=SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg)))):
      mic = Mic()
      with patch("openpilot.selfdrive.v0.micd.messaging.new_message",
                 side_effect=lambda *args, **kwargs: SimpleNamespace(rawAudioData=SimpleNamespace(), soundPressure=SimpleNamespace())):
        indata = np.array([[-1.5], [-1.0], [0.0], [1.0], [1.5]], dtype=np.float32)
        mic.callback(indata, len(indata), None, None)

    self.assertEqual(len(sent), 1)
    pcm = np.frombuffer(sent[0][1].rawAudioData.data, dtype=np.int16)
    np.testing.assert_array_equal(pcm, np.array([-32767, -32767, 0, 32767, 32767], dtype=np.int16))


if __name__ == "__main__":
  unittest.main()
