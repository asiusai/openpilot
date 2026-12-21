#!/usr/bin/env python3
"""modeld on a Dragon: the stock loop of selfdrive/modeld, with the driving model on the NPU via tinygrad DSP."""
import os
# Keep OpenBLAS single-threaded so Parallax CPU work overlapped with the Hexagon DSP does not contend across cores.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import contextlib
import signal

from tinygrad import Device

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.npu.hexagon_model import HexagonModelState


def _stop_on_signal(_signum, _frame):
  raise KeyboardInterrupt


def _finalize_devices() -> None:
  for dev in tuple(Device._opened_devices.values()):
    with contextlib.suppress(Exception):
      dev.finalize()


def main(demo=False):
  signal.signal(signal.SIGTERM, _stop_on_signal)
  states: list[HexagonModelState] = []

  def make_state(cam_w, cam_h, _chestnut):
    state = HexagonModelState(cam_w, cam_h)
    states.append(state)
    return state

  modeld.ModelState = make_state  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  try:
    modeld.main(demo)
  finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for state in states:
      with contextlib.suppress(Exception):
        state.close()
    _finalize_devices()


if __name__ == '__main__':
  try:
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    main(demo=parser.parse_args().demo)
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
