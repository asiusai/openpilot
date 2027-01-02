"""Minimal ctypes wrapper over Linux libasound.so.2 (`default` ALSA dmix/dsnoop)."""
import ctypes
import errno
import numpy as np

SND_PCM_STREAM_PLAYBACK, SND_PCM_STREAM_CAPTURE = 0, 1
SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED = 2, 3
_LIBASOUND = None


def _alsa():
  global _LIBASOUND
  if _LIBASOUND is None:
    lib = ctypes.CDLL("libasound.so.2")
    vp, ci, cu, cl = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_long
    sigs = {
      "snd_pcm_open": ([ctypes.POINTER(vp), ctypes.c_char_p, ci, ci], ci),
      "snd_pcm_close": ([vp], ci),
      "snd_pcm_set_params": ([vp, ci, ci, cu, cu, ci, cu], ci),
      "snd_pcm_prepare": ([vp], ci),
      "snd_pcm_writei": ([vp, vp, ctypes.c_ulong], cl),
      "snd_pcm_readi": ([vp, vp, ctypes.c_ulong], cl),
      "snd_pcm_drain": ([vp], ci),
      "snd_pcm_drop": ([vp], ci),
      "snd_pcm_recover": ([vp, ci, ci], ci),
      "snd_strerror": ([ci], ctypes.c_char_p),
    }
    for name, (argtypes, restype) in sigs.items():
      fn = getattr(lib, name)
      fn.argtypes, fn.restype = argtypes, restype
    _LIBASOUND = lib
  return _LIBASOUND


class AlsaPcm:
  def __init__(self, device: str = "default", *, capture: bool = False,
               rate: int = 48000, channels: int = 2, latency_us: int = 80000):
    self._lib = _alsa()
    self._pcm = ctypes.c_void_p()
    self.channels, self.rate, self.capture = channels, rate, capture
    stream = SND_PCM_STREAM_CAPTURE if capture else SND_PCM_STREAM_PLAYBACK
    if (err := self._lib.snd_pcm_open(ctypes.byref(self._pcm), device.encode(), stream, 0)) < 0:
      raise OSError(-err, f"snd_pcm_open({device}): {self._err(err)}")
    err = self._lib.snd_pcm_set_params(
      self._pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, channels, rate, 1, latency_us,
    )
    if err < 0:
      self.close()
      raise OSError(-err, f"snd_pcm_set_params({device}): {self._err(err)}")

  def _err(self, code: int) -> str:
    msg = self._lib.snd_strerror(code)
    return msg.decode("utf-8", errors="replace") if msg else f"error {code}"

  def _io(self, fn_name: str, buf: np.ndarray, total: int) -> int:
    fn = getattr(self._lib, fn_name)
    done, base, step = 0, buf.ctypes.data, self.channels * 2
    while done < total:
      rc = fn(self._pcm, ctypes.c_void_p(base + done * step), total - done)
      if rc < 0:
        if -rc == errno.EINTR:
          continue
        if (rec := self._lib.snd_pcm_recover(self._pcm, int(rc), 1)) < 0:
          raise OSError(-rec, f"{fn_name}: {self._err(rec)}")
        continue
      done += int(rc)
    return done

  def write_stereo_i16(self, buf: np.ndarray) -> int:
    if not self._pcm:
      return 0
    arr = np.ascontiguousarray(buf, dtype=np.int16)
    return self._io("snd_pcm_writei", arr, arr.size // self.channels)

  def read_stereo_i16(self, frames: int) -> np.ndarray:
    out = np.zeros((frames, self.channels), dtype=np.int16)
    if self._pcm:
      self._io("snd_pcm_readi", out, frames)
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
