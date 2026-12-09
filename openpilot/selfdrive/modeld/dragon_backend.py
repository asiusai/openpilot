"""Select the driving model of a Dragon for its next drive.

NPU: the small driving model on the DSP. GPU: the small driving model on the GPU. BIG_NPU: the big driving model on the DSP.
Driver monitoring runs on the DSP, or on the GPU with GPU. hexagond downloads and loads the DSP models: see npu_models.py.
Until the files of the small models are there, the GPU runs both models. Until the big model is there, BIG_NPU drives with the small one.
"""
import argparse
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import ASIUS_HARDWARE
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.npu_models import MODELS, SMALL, description, present, wanted

PARAM = 'DragonDrivingBackend'
BACKENDS = ('NPU', 'GPU', 'BIG_NPU')
GPU_MODELS = ('driving_tinygrad.pkl', 'dmonitoring_model_tinygrad.pkl')
HEXAGON = Path(BASEDIR) / 'tinygrad_repo/examples/openpilot/hexagon'


def backend(params):
  value = params.get(PARAM) or 'NPU'
  if value not in BACKENDS:
    cloudlog.error(f'{PARAM} {value!r} is not one of {", ".join(BACKENDS)}: NPU')
    return 'NPU'
  return value


def uses_npu(params):
  """The models of this drive run on the DSP. Without the files of the small models they run on the GPU: hexagond downloads the files."""
  if backend(params) == 'GPU':
    return False
  if not present(SMALL):
    cloudlog.error('The NPU model files are missing: the GPU runs the models until hexagond has downloaded them')
    return False
  return True


def driving_descriptions(models):
  """The descriptions of both driving models by the hash of their file"""
  return {(info := description(name, models))['model_sha256']: (name, info) for name in ('driving', 'big')}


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
    for path in [MODELS / name for name in GPU_MODELS] if target == 'GPU' else npu_program(MODELS, target == 'BIG_NPU')[:2]:
      if not path.is_file():
        raise FileNotFoundError(path)
    if mode != 'status':
      if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged'):
        raise ValueError('Select the driving backend while offroad')
      params.put(PARAM, target, block=True)
  except (OSError, ValueError, KeyError) as error:
    parser.exit(1, f'Selected {selected}. {target} unavailable: {error}\n')
  missing = [name for name in wanted(target) if not present([name])]
  note = ''
  if set(missing) & set(SMALL):
    note = '. The GPU runs the models until hexagond has downloaded the files of the small models'
  elif missing:
    note = '. It drives with NPU until hexagond has downloaded the big model'
  print(f'{target} selected for the next drive{note}')


if __name__ == '__main__':
  main()
