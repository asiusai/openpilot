"""Speak the local Bluetooth Numeric Comparison value without network access."""
import os
import threading
import wave
from pathlib import Path

import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.vamos import ANNOUNCEMENTS, PAIRING, read_confirmation, read_announcement

SAMPLE_RATE = 48000


class PairingSpeech:
  # VamOS ships the pairing clips. openpilot speaks them only while it owns the speaker (pairing-speech hook).
  def __init__(self, root: Path = Path('/usr/share/vamos/sounds/pairing'), transform=None):
    self.root = root
    self.transform = transform
    self.digits = {}
    self.outcomes = {}
    self.instructions = {}
    self._loaded = False
    self.request_id = None
    self.announcement_id = None
    self.clip_kind = None
    self.clip = None
    self.offset = 0
    self.lock = threading.Lock()
    self._empty_dir_key: tuple[int, int] | None = None
    self._cache_key: tuple[tuple[tuple[int, int], int | None, int | None] | None, bool, bool] | None = None
    self._cached_status = None
    self._cached_announcement = None

  def _ensure_loaded(self) -> None:
    if self._loaded:
      return
    self._loaded = True
    try:
      for digit in [*'0123456789', *ANNOUNCEMENTS, 'compare', 'confirm_button']:
        with wave.open(str(self.root / f'pairing_{digit}.wav')) as wav:
          if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError('Invalid pairing speech format')
          target = self.digits if digit.isdigit() else self.outcomes if digit in ANNOUNCEMENTS else self.instructions
          samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768.
          if self.transform is not None:
            samples = self.transform(samples)
          target[digit] = samples
    except (OSError, ValueError, wave.Error):
      self.digits.clear()
      self.outcomes.clear()
      self.instructions.clear()
      cloudlog.exception('asius.pairing.speech_unavailable')

  @property
  def playing(self) -> bool:
    return self.clip is not None

  def _pairing_sig(self) -> tuple[tuple[int, int], int | None, int | None] | None:
    try:
      st = os.stat(PAIRING)
    except OSError:
      self._empty_dir_key = None
      return None
    dir_key = (st.st_ino, st.st_mtime_ns)
    if self._empty_dir_key == dir_key:
      return (dir_key, None, None)
    s_m = a_m = None
    try:
      s_m = os.stat(PAIRING / 'status.json').st_mtime_ns
    except OSError:
      pass
    try:
      a_m = os.stat(PAIRING / 'speech.json').st_mtime_ns
    except OSError:
      pass
    self._empty_dir_key = dir_key if s_m is None and a_m is None else None
    return (dir_key, s_m, a_m)

  def update(self, onroad: bool, critical: bool, now: float) -> None:
    sig = self._pairing_sig()
    cache_key = (sig, onroad, critical)
    # Skip repeated JSON reads at 20 Hz when pairing files have not changed and nothing is active.
    if cache_key != self._cache_key or self._cached_status is not None or self._cached_announcement is not None:
      self._cache_key = cache_key
      self._cached_status = None if onroad or critical else read_confirmation(root=PAIRING, now=now)
      self._cached_announcement = None if critical else read_announcement(root=PAIRING, now=now)
    status = None if onroad or critical else self._cached_status
    announcement = None if critical else self._cached_announcement
    # The refusal is useful with ignition on. All actual pairing speech stays offroad.
    if onroad and announcement and announcement['outcome'] != 'busy':
      announcement = None
    if status or announcement:
      self._ensure_loaded()
    with self.lock:
      if not status:
        if self.clip_kind == 'digits' or not announcement:
          self.clip = None
        if announcement and announcement['id'] != self.announcement_id:
          self.announcement_id = announcement['id']
          self.clip = self.outcomes.get(announcement['outcome'])
          self.clip_kind = 'outcome'
          self.offset = 0
        return
      # Do not play an older start message after the comparison has finished.
      if announcement:
        self.announcement_id = announcement['id']
      if status['id'] == self.request_id:
        return
      self.request_id = status['id']
      digits = status.get('digits', '')
      if (len(self.digits) != 10 or len(self.instructions) != 2 or
          len(digits) != 6 or any(digit not in self.digits for digit in digits)):
        self.clip = None
        return
      # Include leading zeros. Clips already have natural word spacing.
      self.clip = np.concatenate([self.instructions['compare'], *[self.digits[digit] for digit in digits],
                                  self.instructions['confirm_button']])
      self.clip_kind = 'digits'
      self.offset = 0

  def mix(self, audio: np.ndarray, volume: float, critical: bool) -> np.ndarray:
    with self.lock:
      if critical:
        self.clip = None
      if self.clip is None:
        return audio
      count = min(len(audio), len(self.clip) - self.offset)
      output = audio * .15
      output[:count] += self.clip[self.offset:self.offset + count] * volume
      self.offset += count
      if self.offset >= len(self.clip):
        self.clip = None
      return np.clip(output, -1., 1.)
