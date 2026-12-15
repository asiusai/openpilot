#!/usr/bin/env python3
"""modeld on a Dragon: the stock loop of selfdrive/modeld, with the driving model that hexagond serves on the NPU."""
import argparse

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.npu.hexagon_model import HexagonModelState


def main(demo=False):
  modeld.ModelState = lambda cam_w, cam_h, chestnut: HexagonModelState(cam_w, cam_h)  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  modeld.main(demo)


if __name__ == '__main__':
  try:
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    main(demo=parser.parse_args().demo)
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
