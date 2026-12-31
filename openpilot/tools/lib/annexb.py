"""Extract raw Annex-B HEVC bitstreams from fragmented MP4 recordings for FrameReader."""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile

from openpilot.tools.lib.exceptions import DataUnreadableError
from openpilot.tools.lib.filereader import FileReader, resolve_name


def annexb_path(fn: str) -> str:
  """Return a raw HEVC path for fn. Fragmented MP4 recordings are converted once and cached."""
  resolved = resolve_name(fn)
  local_file = os.path.isfile(resolved)
  if local_file:
    with open(resolved, "rb") as f:
      if f.read(12)[4:8] != b"ftyp":
        return fn
    size = os.path.getsize(resolved)
    dat = None
  else:
    with FileReader(fn) as f:
      if f.read(12)[4:8] != b"ftyp":
        return fn
      f.seek(0)
      dat = f.read()
    size = len(dat)
  cache_dir = os.path.join(tempfile.gettempdir(), "openpilot_hevc_cache")
  os.makedirs(cache_dir, exist_ok=True)
  out = os.path.join(cache_dir, hashlib.sha256(resolved.encode() + str(size).encode()).hexdigest() + ".hevc")
  if not os.path.isfile(out):
    tmp = f"{out}.{os.getpid()}.tmp"
    try:
      if local_file:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", resolved, "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", tmp],
                       check=True)
      else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", tmp],
                       input=dat, check=True)
      os.replace(tmp, out)
    except subprocess.CalledProcessError as e:
      raise DataUnreadableError(fn) from e
    finally:
      if os.path.exists(tmp):
        os.remove(tmp)
  return out
