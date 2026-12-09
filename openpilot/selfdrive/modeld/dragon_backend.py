"""Select the driving model of a Dragon for its next drive.

NPU: the small driving model on the DSP. GPU: the small driving model on the GPU. BIG_NPU: the big driving model on the DSP.
Driver monitoring runs on the DSP, or on the GPU with GPU. hexagond loads the DSP models. Without a complete download of the big model,
BIG_NPU drives with the small model, and hexagond downloads the big one.
"""
import argparse
import hashlib
import json
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import ASIUS_HARDWARE
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.download_big_model import big_model

MODELS = Path(__file__).resolve().parent / 'models'
PARAM = 'DragonDrivingBackend'
BACKENDS = ('NPU', 'GPU', 'BIG_NPU')
SOURCES = {'driving': 'driving_supercombo.onnx', 'monitoring': 'dmonitoring_model.onnx'}
BIG_SOURCE = 'big_driving_tinygrad.pkl'
GPU_MODELS = ('driving_tinygrad.pkl', 'dmonitoring_model_tinygrad.pkl')
HEXAGON = Path(BASEDIR) / 'tinygrad_repo/examples/openpilot/hexagon'


def backend(params):
  value = params.get(PARAM) or 'NPU'
  if value not in BACKENDS:
    cloudlog.error(f'{PARAM} {value!r} is not one of {", ".join(BACKENDS)}: NPU')
    return 'NPU'
  return value


def file_sha256(path):
  with path.open('rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def npu_model(models, name):
  """Return an NPU model file and its description. name: driving, monitoring or big.
  The build converts the small driving model and driver monitoring. The big driving model is downloaded."""
  if name == 'big':
    path, info = big_model(models)
  else:
    path = models / f'driving_npu/{name}.bin'
    info = json.loads(path.with_suffix('.json').read_bytes())
    if file_sha256(models / SOURCES[name]) != info['source_sha256']:
      raise ValueError(f'The NPU model was made from a different {SOURCES[name]}')
  if file_sha256(path) != info['model_sha256']:
    raise ValueError(f'{path.name} differs from its description')
  return path, info


def driving_descriptions(models):
  """The descriptions of both driving models by the hash of their file, without reading the files"""
  infos = {'driving': json.loads((models / 'driving_npu/driving.json').read_bytes()), 'big': big_model(models)[1]}
  return {info['model_sha256']: (name, info) for name, info in infos.items()}


def npu_program(models, big=False):
  """Return the DSP shell, the DSP program for a driving model and driver monitoring, and its entry. Its source is next to it."""
  shell = models / 'driving_npu/fastrpc_shell_unsigned_3'
  return (shell, HEXAGON / 'big/big.dsp', 'big_invoke') if big else (shell, HEXAGON / 'dsp/model.dsp', 'model_invoke')


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('mode', choices=('status', *BACKENDS), nargs='?', default='status')
  mode = parser.parse_args().mode
  if not ASIUS_HARDWARE:
    parser.exit(1, 'This selector requires an Asius Dragon.\n')
  params = Params()
  selected = backend(params)
  target = selected if mode == 'status' else mode
  try:
    paths = [MODELS / name for name in GPU_MODELS] if target == 'GPU' else [*npu_program(MODELS)[:2], *(npu_model(MODELS, n)[0] for n in SOURCES)]
    for path in paths:
      if not path.is_file():
        raise FileNotFoundError(path)
    if mode != 'status':
      if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged'):
        raise ValueError('Select the driving backend while offroad')
      params.put(PARAM, target, block=True)
  except (OSError, ValueError, KeyError) as error:
    parser.exit(1, f'Selected {selected}. {target} unavailable: {error}\n')
  big = target == 'BIG_NPU' and not big_model(MODELS)[0].is_file()
  print(f'{target} selected for the next drive' + ('. It drives with NPU until hexagond has downloaded the big model' if big else ''))


if __name__ == '__main__':
  main()
