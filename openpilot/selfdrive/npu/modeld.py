#!/usr/bin/env python3
"""modeld on a Dragon: the stock loop of selfdrive/modeld, with the driving model that hexagond serves on the NPU."""
import argparse
import sys
import types

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.npu.hexagon_model import HexagonModelState


def _stub_tinygrad() -> None:
  if 'tinygrad' in sys.modules:
    return
  for name in ('tinygrad', 'tinygrad.device', 'tinygrad.dtype', 'tinygrad.engine', 'tinygrad.engine.jit',
               'tinygrad.codegen', 'tinygrad.codegen.compile', 'tinygrad.tensor', 'tinygrad.helpers', 'tinygrad.uop', 'tinygrad.uop.ops'):
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda name: None
    sys.modules[name] = mod


def main(demo=False):
  _stub_tinygrad()
  from openpilot.selfdrive.modeld import modeld
  modeld.ModelState = lambda cam_w, cam_h, chestnut: HexagonModelState(cam_w, cam_h)  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  modeld.main(demo)


if __name__ == '__main__':
  try:
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    main(demo=parser.parse_args().demo)
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
