"""The model files of a Dragon's NPU. They are on Hugging Face: models/driving_npu/models.json has the address and the hashes of each one.

driving and monitoring are the small models, big is the big driving model. tinygrad's examples/openpilot/hexagon makes them on a PC.
hexagond runs this script with --background when a file for the selected backend is missing. The updater runs the script of a new
version, so that the new version can drive without a network. The folder is outside of the source tree, because an update cleans the tree.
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
MODELS = Path(__file__).resolve().parent / 'models'
SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx', 'big': 'big_driving_tinygrad.pkl'}
SMALL = ('driving', 'monitoring')
BUSY = 3        # exit code: another download runs


def description(name, models=MODELS):
  """Address, size and hashes of a model file, the hash of its source, and the places of its outputs"""
  return json.loads((models / 'driving_npu/models.json').read_bytes())[name]


def model_path(name, models=MODELS):
  return FOLDER / f'{description(name, models)["model_sha256"]}.bin'


def present(names, models=MODELS):
  return all(model_path(name, models).is_file() for name in names)


def wanted(selected):
  """The files for a backend. BIG_NPU drives with the small model until the big one is there."""
  return {'GPU': (), 'BIG_NPU': (*SMALL, 'big')}.get(selected, SMALL)


def npu_model(models, name):
  """Return a model file and its description. A file with a wrong hash is deleted, so that hexagond downloads it again."""
  path, info = model_path(name, models), description(name, models)
  with path.open('rb') as f:
    correct = hashlib.file_digest(f, 'sha256').hexdigest() == info['model_sha256']
  if not correct:
    path.unlink()
    raise ValueError(f'{path} had a wrong hash')
  return path, info


def fetch(url, size, sha256, path, timeout=180.):
  """Continue a download until the file is complete, or until nothing arrives for the timeout."""
  FOLDER.mkdir(parents=True, exist_ok=True)
  with (FOLDER / 'download.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)        # BlockingIOError while another download runs
    part, end = path.with_suffix('.part'), time.monotonic() + timeout
    while not path.is_file() and (have := part.stat().st_size if part.is_file() else 0) < size:
      print(f'Downloading {url}: {have >> 20} of {size >> 20} MB', flush=True)
      try:
        request = urllib.request.Request(url, headers={'Range': f'bytes={have}-', 'User-Agent': 'openpilot'})
        with urllib.request.urlopen(request, timeout=30) as response, part.open('ab' if response.status == 206 else 'wb') as f:
          while data := response.read(1 << 20):
            f.write(data)
            end = time.monotonic() + timeout
      except (OSError, http.client.HTTPException) as error:
        if time.monotonic() > end:
          raise RuntimeError(f'Cannot download {url}. Connect the device to the internet') from error
        time.sleep(5)
    if path.is_file():
      return
    with part.open('rb+') as f:
      correct = hashlib.file_digest(f, 'sha256').hexdigest() == sha256
      os.fsync(f.fileno())
    if not correct:
      part.unlink()
      raise RuntimeError(f'The download of {url} has a wrong hash')
    part.rename(path)


def download(names, models=MODELS):
  for name in names:
    info = description(name, models)
    fetch(info['url'], info['size'], info['model_sha256'], model_path(name, models))


def calibration(name, models=MODELS):
  """The calibration file of a small model, for tests: activation ranges and the exact layers of the DSP"""
  info = description(name, models)
  path = FOLDER / f'{info["calibration_sha256"]}.npz'
  fetch(info['calibration_url'], info['calibration_size'], info['calibration_sha256'], path)
  return path


def remove_older(models=MODELS):
  """Delete the model files of older versions. A newer file can belong to an update that is not installed yet."""
  current = [p for name in SOURCES if (p := model_path(name, models)).is_file()]
  for other in FOLDER.glob('*.bin') if current else ():
    if other not in current and other.stat().st_mtime < min(p.stat().st_mtime for p in current):
      other.unlink()


if __name__ == '__main__':
  from openpilot.common.hardware import ASIUS_HARDWARE
  from openpilot.common.params import Params
  if '--background' in sys.argv:                 # from hexagond, which can have the real-time priority of the models
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.sched_setaffinity(0, range(os.cpu_count() or 1))
    os.nice(10)
  if ASIUS_HARDWARE:
    try:
      download(wanted(Params().get('DragonDrivingBackend') or 'NPU'))
    except BlockingIOError:
      sys.exit(BUSY)
