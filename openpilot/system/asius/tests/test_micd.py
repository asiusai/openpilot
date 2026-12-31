import unittest

import numpy as np

from openpilot.selfdrive.v0.micd import FFT_SAMPLES, REFERENCE_SPL, _HANNING, get_a_weighting_filter, weighted_spl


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


if __name__ == "__main__":
  unittest.main()
