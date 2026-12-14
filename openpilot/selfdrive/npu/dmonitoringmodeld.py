#!/usr/bin/env python3
"""dmonitoringmodeld on a Dragon: the stock loop of selfdrive/modeld, with the driver monitoring model on the NPU."""
import sys
import types

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.npu.hexagon_model import HexagonMonitoringState


def _stub_tinygrad() -> None:
  if 'tinygrad' in sys.modules:
    return
  for name in ('tinygrad', 'tinygrad.tensor'):
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda name: None
    sys.modules[name] = mod


def main():
  _stub_tinygrad()
  from openpilot.selfdrive.modeld import dmonitoringmodeld
  dmonitoringmodeld.ModelState = HexagonMonitoringState  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  dmonitoringmodeld.main()


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
