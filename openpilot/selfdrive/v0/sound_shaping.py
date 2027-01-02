"""Audio DSP shaping for the Asius v0 16x9 mm open-back micro-speaker."""
from __future__ import annotations

import math

import numpy as np

SAMPLE_RATE = 48000
V0_HPF_HZ = 800.0
V0_PRESENCE_HZ = 1450.0
V0_PRESENCE_DB = 4.0
V0_PRESENCE_Q = 0.9
V0_CHIME_DRIVE = 2.5
V0_CHIME_KNEE = 0.55
V0_CHIME_PEAK = 0.95
V0_SPEECH_PEAK = 0.85
V0_ENV_SIGMA_S = 0.008


def _hpf_coeffs() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  w0 = 2.0 * math.pi * V0_HPF_HZ / SAMPLE_RATE
  cw, sw = math.cos(w0), math.sin(w0)
  alpha = sw / math.sqrt(2.0)
  a0 = 1.0 + alpha
  return (
    ((1.0 + cw) / (2.0 * a0), -(1.0 + cw) / a0, (1.0 + cw) / (2.0 * a0)),
    (1.0, -2.0 * cw / a0, (1.0 - alpha) / a0),
  )


def _presence_coeffs() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  amp = 10.0 ** (V0_PRESENCE_DB / 40.0)
  wp = 2.0 * math.pi * V0_PRESENCE_HZ / SAMPLE_RATE
  cwp, swp = math.cos(wp), math.sin(wp)
  alphap = swp / (2.0 * V0_PRESENCE_Q)
  ap0 = 1.0 + alphap / amp
  return (
    ((1.0 + alphap * amp) / ap0, -2.0 * cwp / ap0, (1.0 - alphap * amp) / ap0),
    (1.0, -2.0 * cwp / ap0, (1.0 - alphap / amp) / ap0),
  )


def _biquad_response(z1: np.ndarray, z2: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
  return (b[0] + b[1] * z1 + b[2] * z2) / (1.0 + a[1] * z1 + a[2] * z2)


def _apply_biquads_fft(samples: np.ndarray, *filters: tuple[tuple[float, float, float], tuple[float, float, float]],
                       spectrum: np.ndarray | None = None, nfft: int | None = None) -> np.ndarray:
  n = len(samples)
  if n == 0:
    return samples.astype(np.float64)
  if nfft is None:
    nfft = 1 << int(math.ceil(math.log2(n + 2048)))
  if spectrum is None:
    spectrum = np.fft.rfft(samples.astype(np.float64), n=nfft)
  w = 2.0 * np.pi * np.fft.rfftfreq(nfft)
  z1 = np.exp(-1j * w)
  z2 = z1 * z1
  h = np.ones_like(z1)
  for b, a in filters:
    h *= _biquad_response(z1, z2, b, a)
  return np.fft.irfft(spectrum * h, n=nfft)[:n]


_HPF_FILTER = _hpf_coeffs()
_PRESENCE_FILTER = _presence_coeffs()


def shape_v0_speech(samples: np.ndarray) -> np.ndarray:
  # Protect the 16x9 mm v0 micro-speaker below its ~850 Hz resonance where >0.45 amplitude pops.
  y = _apply_biquads_fft(samples, _HPF_FILTER)
  peak = float(np.max(np.abs(y))) if len(y) else 0.0
  if peak > V0_SPEECH_PEAK:
    y *= V0_SPEECH_PEAK / peak
  return np.clip(y, -V0_SPEECH_PEAK, V0_SPEECH_PEAK).astype(np.float32)


def shape_v0_sound(samples: np.ndarray) -> np.ndarray:
  # Keep pure high-frequency sirens untouched (0% energy below 850 Hz) at full loudness.
  n = len(samples)
  if n == 0:
    return samples.astype(np.float32)
  x = samples.astype(np.float64)
  nfft = 1 << int(math.ceil(math.log2(n + 2048)))
  rfft_x = np.fft.rfft(x, n=nfft)
  spec = rfft_x.real * rfft_x.real + rfft_x.imag * rfft_x.imag
  freqs = np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE)
  low_frac = float(np.sum(spec[freqs < V0_HPF_HZ])) / (float(np.sum(spec)) + 1e-12)
  if low_frac < 0.01:
    return np.clip(samples, -0.99, 0.99).astype(np.float32)

  # Combine the 800 Hz HPF and 1450 Hz presence boost into a single FFT pass, reusing rfft_x.
  y = _apply_biquads_fft(x, _HPF_FILTER, _PRESENCE_FILTER, spectrum=rfft_x, nfft=nfft)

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
