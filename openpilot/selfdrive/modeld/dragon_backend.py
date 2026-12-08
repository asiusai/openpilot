"""Select where the small driving model and the driver monitoring model run on a Dragon's next drive."""
import argparse
import hashlib
import json
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import ASIUS_HARDWARE
from openpilot.common.params import Params

MODELS = Path(__file__).resolve().parent / 'models'
PARAM = 'DragonDrivingBackend'
SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx'}
GPU_MODELS = ('driving_tinygrad.pkl', 'dmonitoring_model_tinygrad.pkl')


def backend(params):
  value = params.get(PARAM)
  if value is None:
    return 'npu'
  if value not in ('npu', 'gpu'):
    raise ValueError(f'Invalid Dragon driving backend {value!r}')
  return value


def file_sha256(path):
  with path.open('rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def npu_model(models, name):
  """Return the NPU model file from the build, and its description."""
  path = models / f'driving_npu/{name}.bin'
  info = json.loads(path.with_suffix('.json').read_bytes())
  if file_sha256(models / SOURCES[name]) != info['source_sha256']:
    raise ValueError(f'The NPU model was made from a different {SOURCES[name]}')
  if file_sha256(path) != info['model_sha256']:
    raise ValueError(f'{path.name} differs from its description')
  return path, info


def npu_program(models):
  """Return the DSP shell, and the DSP program for both models. Its source is next to it."""
  return models / 'driving_npu/fastrpc_shell_unsigned_3', Path(BASEDIR) / 'tinygrad_repo/examples/openpilot/hexagon/dsp/model.dsp'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('mode', choices=('status', 'gpu', 'npu'), nargs='?', default='status')
  mode = parser.parse_args().mode
  if not ASIUS_HARDWARE:
    parser.exit(1, 'This selector requires an Asius Dragon.\n')
  params = Params()
  selected = backend(params)
  target = selected if mode == 'status' else mode
  try:
    for path in [*npu_program(MODELS), *(npu_model(MODELS, name)[0] for name in SOURCES)] if target == 'npu' else [MODELS / name for name in GPU_MODELS]:
      if not path.is_file():
        raise FileNotFoundError(path)
    if mode != 'status':
      if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged'):
        raise ValueError('Select the driving backend while offroad')
      params.put(PARAM, target, block=True)
  except (OSError, ValueError, KeyError) as error:
    parser.exit(1, f'Selected {selected}. {target} unavailable: {error}\n')
  print(f'{target} selected for the next drive')


if __name__ == '__main__':
  main()
