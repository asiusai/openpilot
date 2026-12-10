"""The model files of a Dragon's NPU. They are in the submodule npu_models_repo, a repository on Hugging Face, with their descriptions in models.json.

driving and monitoring are the small models, big is the big driving model. tinygrad's examples/openpilot/hexagon makes them on a PC.
"""
import hashlib
import json
from pathlib import Path

from openpilot.common.basedir import BASEDIR

FILES = Path(BASEDIR) / 'npu_models_repo'
MODELS = Path(__file__).resolve().parent / 'models'         # the sources
SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx', 'big': 'big_driving_tinygrad.pkl'}


def description(name):
  """The hash of a model file, the hash of its source, and the places of its outputs"""
  return json.loads((FILES / 'models.json').read_bytes())[name]


def npu_model(name):
  """Return a model file and its description."""
  path, info = FILES / f'{name}.bin', description(name)
  with path.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != info['model_sha256']:
      raise ValueError(f'{path} is not the file of models.json. Run git submodule update --init, with git-lfs installed')
  return path, info


def calibration(name):
  """The calibration file of a small model, for tests: activation ranges and the exact layers of the DSP"""
  return FILES / f'{name}_calibration.npz'
