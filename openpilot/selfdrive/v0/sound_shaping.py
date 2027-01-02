"""Audio DSP shaping for the Asius v0 16x9 mm open-back micro-speaker."""
from __future__ import annotations

import math
import numpy as np

SAMPLE_RATE = 48000
V0_HPF_HZ, V0_PRESENCE_HZ, V0_PRESENCE_DB, V0_PRESENCE_Q = 800.0, 1450.0, 4.0, 0.9
V0_CHIME_DRIVE, V0_CHIME_KNEE, V0_CHIME_PEAK, V0_SPEECH_PEAK, V0_ENV_SIGMA_S = 2.5, 0.55, 0.95, 0.85, 0.008


def _make_filters():
  w0 = 2.0 * math.pi * V0_HPF_HZ / SAMPLE_RATE
  cw, sw = math.cos(w0), math.sin(w0)
  a0 = 1.0 + (alpha := sw / math.sqrt(2.0))
  hpf = (((1.0 + cw) / (2.0 * a0), -(1.0 + cw) / a0, (1.0 + cw) / (2.0 * a0)), (1.0, -2.0 * cw / a0, (1.0 - alpha) / a0))
  amp = 10.0 ** (V0_PRESENCE_DB / 40.0)
  wp = 2.0 * math.pi * V0_PRESENCE_HZ / SAMPLE_RATE
  cwp, swp = math.cos(wp), math.sin(wp)
  ap = swp / (2.0 * V0_PRESENCE_Q)
  ap0 = 1.0 + ap / amp
  presence = (((1.0 + ap * amp) / ap0, -2.0 * cwp / ap0, (1.0 - ap * amp) / ap0), (1.0, -2.0 * cwp / ap0, (1.0 - ap / amp) / ap0))
  return hpf, presence


_HPF_FILTER, _PRESENCE_FILTER = _make_filters()


def _apply_biquads(samples: np.ndarray, *filters, spectrum: np.ndarray | None = None, nfft: int | None = None) -> np.ndarray:
  n = len(samples)
  if n == 0:
    return samples.astype(np.float64)
  nfft = nfft or (1 << int(math.ceil(math.log2(n + 2048))))
  spec = np.fft.rfft(samples.astype(np.float64), n=nfft) if spectrum is None else spectrum
  z1 = np.exp(-1j * (2.0 * np.pi * np.fft.rfftfreq(nfft)))
  z2 = z1 * z1
  h = np.ones_like(z1)
  for b, a in filters:
    h *= (b[0] + b[1] * z1 + b[2] * z2) / (1.0 + a[1] * z1 + a[2] * z2)
  return np.fft.irfft(spec * h, n=nfft)[:n]


def shape_v0_speech(samples: np.ndarray) -> np.ndarray:
  y = _apply_biquads(samples, _HPF_FILTER)
  if len(y) and (peak := float(np.max(np.abs(y)))) > V0_SPEECH_PEAK:
    y *= V0_SPEECH_PEAK / peak
  return np.clip(y, -V0_SPEECH_PEAK, V0_SPEECH_PEAK).astype(np.float32)


def shape_v0_sound(samples: np.ndarray) -> np.ndarray:
  n = len(samples)
  if n == 0:
    return samples.astype(np.float32)
  x = samples.astype(np.float64)
  nfft = 1 << int(math.ceil(math.log2(n + 2048)))
  rfft_x = np.fft.rfft(x, n=nfft)
  spec = rfft_x.real ** 2 + rfft_x.imag ** 2
  if float(np.sum(spec[np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE) < V0_HPF_HZ])) / (float(np.sum(spec)) + 1e-12) < 0.01:
    return np.clip(samples, -0.99, 0.99).astype(np.float32)

  y = _apply_biquads(x, _HPF_FILTER, _PRESENCE_FILTER, spectrum=rfft_x, nfft=nfft) * V0_CHIME_DRIVE
  nfft = 1 << int(math.ceil(math.log2(n + 4096)))
  h = np.zeros(nfft, dtype=np.float64)
  h[0] = h[nfft // 2] = 1.0
  h[1:nfft // 2] = 2.0
  env = np.abs(np.fft.ifft(np.fft.fft(y, n=nfft) * h))[:n]
  w_env = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE)
  env_s = np.fft.irfft(np.fft.rfft(env, n=nfft) * np.exp(-0.5 * (w_env * V0_ENV_SIGMA_S) ** 2), n=nfft)[:n]
  over = np.maximum(env_s - V0_CHIME_KNEE, 0.0)
  target = V0_CHIME_KNEE + (V0_CHIME_PEAK - V0_CHIME_KNEE) * np.tanh(over / (V0_CHIME_PEAK - V0_CHIME_KNEE))
  y *= np.where(env_s > V0_CHIME_KNEE, target / np.maximum(env_s, 1e-6), 1.0)
  if (peak := float(np.max(np.abs(y)))) > V0_CHIME_PEAK:
    y *= V0_CHIME_PEAK / peak
  return np.clip(y, -0.99, 0.99).astype(np.float32)
