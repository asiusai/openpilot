"""Get the big driving model for the NPU from Hugging Face. It is too large for GitHub.

hexagond runs this script with --background when BIG_NPU is selected and the file is missing. The updater runs the script of a new
version with --selected: it then gets the file only with BIG_NPU, so that the new version can drive without a network.
The folder is outside of the source tree, because an update cleans the tree.
"""
import fcntl
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

FOLDER = Path('/data/npu_models')
BUSY = 3        # exit code: another download runs


def big_model(models):
  """Return the path of the model file, and its description."""
  info = json.loads((models / 'driving_npu/big.json').read_bytes())
  return FOLDER / f'{info["model_sha256"]}.bin', info


def download_big_model(models, timeout=180.):
  """Continue until the file is complete, or until nothing arrives for the timeout."""
  path, info = big_model(models)
  if not path.is_file():
    download(path, info, timeout)


def download(path, info, timeout):
  FOLDER.mkdir(parents=True, exist_ok=True)
  with (FOLDER / 'download.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)        # BlockingIOError while another download runs
    part, end = path.with_suffix('.part'), time.monotonic() + timeout
    while not path.is_file() and (size := part.stat().st_size if part.is_file() else 0) < info['size']:
      print(f'Downloading the big driving model: {size >> 20} of {info["size"] >> 20} MB', flush=True)
      try:
        request = urllib.request.Request(info['url'], headers={'Range': f'bytes={size}-', 'User-Agent': 'openpilot'})
        with urllib.request.urlopen(request, timeout=30) as response, part.open('ab' if response.status == 206 else 'wb') as f:
          while data := response.read(1 << 20):
            f.write(data)
            end = time.monotonic() + timeout
      except (OSError, http.client.HTTPException) as error:
        if time.monotonic() > end:
          raise RuntimeError('Cannot download the big driving model. Connect the device to the internet') from error
        time.sleep(5)
    if path.is_file():
      return
    with part.open('rb+') as f:
      correct = hashlib.file_digest(f, 'sha256').hexdigest() == info['model_sha256']
      os.fsync(f.fileno())
    if not correct:
      part.unlink()
      raise RuntimeError('The downloaded big driving model has a wrong hash')
    part.rename(path)


def remove_older(path):
  """Delete the files of older versions. A newer file can belong to an update that is not installed yet."""
  for other in FOLDER.glob('*.bin'):
    if other != path and other.stat().st_mtime < path.stat().st_mtime:
      other.unlink()


if __name__ == '__main__':
  if '--background' in sys.argv:                 # from hexagond, which can have the real-time priority of the models
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.sched_setaffinity(0, range(os.cpu_count() or 1))
    os.nice(10)
  if '--selected' in sys.argv:
    from openpilot.common.params import Params
    if Params().get('DragonDrivingBackend') != 'BIG_NPU':
      sys.exit(0)
  try:
    download_big_model(Path(__file__).resolve().parent / 'models')
  except BlockingIOError:
    sys.exit(BUSY)
