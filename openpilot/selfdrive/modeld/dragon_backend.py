"""Select the driving model of a Dragon for its next drive.

BIG_NPU (default): the big driving model on the DSP. NPU: the small driving model on the DSP.
Driver monitoring always runs on the DSP. hexagond loads the DSP models: see npu_models.py.
"""
import argparse
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import ASIUS_HARDWARE
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.npu_models import FILES, description

PARAM = 'DragonDrivingBackend'
BACKENDS = ('BIG_NPU', 'NPU')         # the first one is the default
HEXAGON = Path(BASEDIR) / 'tinygrad_repo/examples/openpilot/hexagon'


def backend(params):
  value = params.get(PARAM) or BACKENDS[0]
  if value not in BACKENDS:
    cloudlog.error(f'{PARAM} {value!r} is not one of {", ".join(BACKENDS)}: {BACKENDS[0]}')
    return BACKENDS[0]
  return value


def driving_descriptions():
  """The descriptions of both driving models by the hash of their file"""
  return {(info := description(name))['model_sha256']: (name, info) for name in ('driving', 'big')}


def npu_program(big=False):
  """Return the DSP shell, the DSP program for a driving model and driver monitoring, and its entry. Its source is next to it."""
  shell = FILES / 'fastrpc_shell_unsigned_3'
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
    big = target == 'BIG_NPU'
    for path in [*npu_program(big)[:2], FILES / ('big.bin' if big else 'driving.bin'), FILES / 'monitoring.bin']:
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
