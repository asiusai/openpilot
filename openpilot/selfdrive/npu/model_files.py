"""The model files of a Dragon's NPU: models/NAME.bin, Git LFS files, with their descriptions in models/models.json.

driving and monitoring are the small models, big is the big driving model. convert/ makes them on a PC.
A Dragon skips the LFS files that it does not drive with (tools/lfs.sh): lfs_file() gets one of them when a test needs it.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from openpilot.common.basedir import BASEDIR

MODELS = Path(__file__).resolve().parent / 'models'
SOURCES = Path(BASEDIR) / 'openpilot/selfdrive/modeld/models'           # comma's models, for the comparisons
SMALL_SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx'}
POINTER = b'version https://git-lfs.github.com/spec/v1\n'


def description(name):
  """The hash of a model file, the hash of its source, and the places of its outputs"""
  return json.loads((MODELS / 'models.json').read_bytes())[name]


def driving_descriptions():
  """The descriptions of both driving models by the hash of their file"""
  return {(info := description(name))['model_sha256']: (name, info) for name in ('driving', 'big')}


def pointer(path):
  """(sha256, size) of an LFS file that is only a pointer, else None"""
  with open(path, 'rb') as f:
    start = f.read(200)
  if not start.startswith(POINTER):
    return None
  fields = dict(line.split(' ', 1) for line in start.decode().splitlines()[1:])
  return fields['oid'].removeprefix('sha256:'), int(fields['size'])


def sha256(path):
  """The SHA-256 of a file, also of one that is only an LFS pointer"""
  if (found := pointer(path)) is not None:
    return found[0]
  with open(path, 'rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def lfs_file(path):
  """The content of an LFS file: the file, or for a pointer the downloaded object in the LFS store"""
  if (found := pointer(path)) is None:
    return Path(path)
  code = 'import sys, lfs; print(lfs.download_one(sys.argv[1], int(sys.argv[2])))'
  return Path(subprocess.run([sys.executable, '-c', code, *map(str, found)], cwd=BASEDIR, check=True, capture_output=True, text=True).stdout.strip())


def npu_model(name):
  """Return a model file and its description."""
  path, info = MODELS / f'{name}.bin', description(name)
  if pointer(path) is not None or sha256(path) != info['model_sha256']:
    raise ValueError(f'{path} is not the file of models.json. Run tools/lfs.sh pull')
  return path, info


def calibration(name):
  """The calibration file of a small model, for tests: activation ranges and the exact layers of the DSP"""
  return lfs_file(MODELS / f'{name}_calibration.npz')


def source(name):
  """The ONNX file of a small model, for tests"""
  return lfs_file(SOURCES / SMALL_SOURCES[name])
