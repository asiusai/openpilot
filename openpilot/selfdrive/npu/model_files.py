"""The model files of a Dragon's NPU: models/NAME.safetensors, Git LFS files with named integer tensors (layout.py).

driving and monitoring are the small models, big is the big driving model. convert/ makes them on a PC.
A Dragon skips the LFS files that it does not drive with (tools/lfs.sh): lfs_file() gets one of them when a test needs it.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.npu import layout

MODELS = Path(__file__).resolve().parent / 'models'
SOURCES = Path(BASEDIR) / 'openpilot/selfdrive/modeld/models'           # comma's models, for the comparisons
SMALL_SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx'}
POINTER = b'version https://git-lfs.github.com/spec/v1\n'


def path(name):
  return MODELS / f'{name}.safetensors'


def description(name):
  """The metadata of a model file: the hash of its source and of its DSP bytes, the places of its outputs, and the layout program"""
  return layout.metadata(path(name))


def driving_descriptions():
  """The descriptions of both driving models by the hash of their DSP bytes"""
  return {(info := description(name))['dsp_sha256']: (name, info) for name in ('driving', 'big')}


def pointer(file):
  """(sha256, size) of an LFS file that is only a pointer, else None"""
  with open(file, 'rb') as f:
    start = f.read(200)
  if not start.startswith(POINTER):
    return None
  fields = dict(line.split(' ', 1) for line in start.decode().splitlines()[1:])
  return fields['oid'].removeprefix('sha256:'), int(fields['size'])


def sha256(file):
  """The SHA-256 of a file, also of one that is only an LFS pointer"""
  if (found := pointer(file)) is not None:
    return found[0]
  with open(file, 'rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def lfs_file(file):
  """The content of an LFS file: the file, or for a pointer the downloaded object in the LFS store"""
  if (found := pointer(file)) is None:
    return Path(file)
  code = 'import sys, lfs; print(lfs.download_one(sys.argv[1], int(sys.argv[2])))'
  return Path(subprocess.run([sys.executable, '-c', code, *map(str, found)], cwd=BASEDIR, check=True, capture_output=True, text=True).stdout.strip())


def npu_model(name):
  """The bytes that the DSP program loads, and the metadata of the model file"""
  if pointer(path(name)) is not None:
    raise ValueError(f'{path(name)} is only an LFS pointer. Run tools/lfs.sh pull')
  return layout.build(path(name))


def calibration(name):
  """The calibration file of a small model, for tests: activation ranges and the exact layers of the DSP"""
  return lfs_file(MODELS / f'{name}_calibration.npz')


def source(name):
  """The ONNX file of a small model, for tests"""
  return lfs_file(SOURCES / SMALL_SOURCES[name])
