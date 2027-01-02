"""Minimal ctypes wrapper over Linux libasound.so.2 (`default` ALSA dmix/dsnoop)."""
import ctypes
import errno
import numpy as np

SND_PCM_STREAM_PLAYBACK = 0
SND_PCM_STREAM_CAPTURE = 1
SND_PCM_FORMAT_S16_LE = 2
SND_PCM_ACCESS_RW_INTERLEAVED = 3

_LIBASOUND = None


def _alsa():
  global _LIBASOUND
  if _LIBASOUND is None:
    lib = ctypes.CDLL("libasound.so.2")
    lib.snd_pcm_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.snd_pcm_open.restype = ctypes.c_int
    lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_close.restype = ctypes.c_int
    lib.snd_pcm_set_params.argtypes = [
      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_uint,
    ]
    lib.snd_pcm_set_params.restype = ctypes.c_int
    lib.snd_pcm_prepare.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_prepare.restype = ctypes.c_int
    lib.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    lib.snd_pcm_writei.restype = ctypes.c_long
    lib.snd_pcm_readi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    lib.snd_pcm_readi.restype = ctypes.c_long
    lib.snd_pcm_drain.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_drain.restype = ctypes.c_int
    lib.snd_pcm_drop.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_drop.restype = ctypes.c_int
    lib.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.snd_pcm_recover.restype = ctypes.c_int
    lib.snd_strerror.argtypes = [ctypes.c_int]
    lib.snd_strerror.restype = ctypes.c_char_p
    _LIBASOUND = lib
  return _LIBASOUND


class AlsaPcm:
  def __init__(self, device: str = "default", *, capture: bool = False,
               rate: int = 48000, channels: int = 2, latency_us: int = 80000):
    self._lib = _alsa()
    self._pcm = ctypes.c_void_p()
    self.channels = channels
    self.rate = rate
    self.capture = capture
    stream = SND_PCM_STREAM_CAPTURE if capture else SND_PCM_STREAM_PLAYBACK
    err = self._lib.snd_pcm_open(ctypes.byref(self._pcm), device.encode(), stream, 0)
    if err < 0:
      raise OSError(-err, f"snd_pcm_open({device}): {self._err(err)}")
    err = self._lib.snd_pcm_set_params(
      self._pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
      channels, rate, 1, latency_us,
    )
    if err < 0:
      self.close()
      raise OSError(-err, f"snd_pcm_set_params({device}): {self._err(err)}")

  def _err(self, code: int) -> str:
    msg = self._lib.snd_strerror(code)
    return msg.decode("utf-8", errors="replace") if msg else f"error {code}"

  def write_stereo_i16(self, buf: np.ndarray) -> int:
    if not self._pcm:
      return 0
    arr = np.ascontiguousarray(buf, dtype=np.int16)
    total = arr.size // self.channels
    written = 0
    base = arr.ctypes.data
    frame_bytes = self.channels * 2
    while written < total:
      rc = self._lib.snd_pcm_writei(self._pcm, ctypes.c_void_p(base + written * frame_bytes), total - written)
      if rc < 0:
        if -rc == errno.EINTR:
          continue
        rec = self._lib.snd_pcm_recover(self._pcm, int(rc), 1)
        if rec < 0:
          raise OSError(-rec, f"snd_pcm_writei: {self._err(rec)}")
        continue
      written += int(rc)
    return written

  def read_stereo_i16(self, frames: int) -> np.ndarray:
    if not self._pcm:
      return np.zeros((frames, self.channels), dtype=np.int16)
    out = np.empty((frames, self.channels), dtype=np.int16)
    got = 0
    base = out.ctypes.data
    frame_bytes = self.channels * 2
    while got < frames:
      rc = self._lib.snd_pcm_readi(self._pcm, ctypes.c_void_p(base + got * frame_bytes), frames - got)
      if rc < 0:
        if -rc == errno.EINTR:
          continue
        rec = self._lib.snd_pcm_recover(self._pcm, int(rc), 1)
        if rec < 0:
          raise OSError(-rec, f"snd_pcm_readi: {self._err(rec)}")
        continue
      got += int(rc)
    return out

  def drain(self) -> None:
    if self._pcm and not self.capture:
      self._lib.snd_pcm_drain(self._pcm)

  def drop(self) -> None:
    if self._pcm:
      self._lib.snd_pcm_drop(self._pcm)

  def close(self) -> None:
    if self._pcm:
      self._lib.snd_pcm_close(self._pcm)
      self._pcm = ctypes.c_void_p()

  def __enter__(self):
    return self

  def __exit__(self, *_exc):
    self.close()
