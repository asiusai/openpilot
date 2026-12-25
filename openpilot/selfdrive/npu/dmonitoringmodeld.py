#!/usr/bin/env python3
"""dmonitoringmodeld on a Dragon: the stock loop of selfdrive/modeld, with the driver monitoring model on the NPU."""
import contextlib
import signal

from tinygrad import Device

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import dmonitoringmodeld
from openpilot.selfdrive.npu.hexagon_model import HexagonMonitoringState


def _stop_on_signal(_signum, _frame):
  raise KeyboardInterrupt


def _finalize_devices() -> None:
  for dev in tuple(Device._opened_devices.values()):
    with contextlib.suppress(Exception):
      dev.finalize()


def main():
  signal.signal(signal.SIGTERM, _stop_on_signal)
  dmonitoringmodeld.ModelState = HexagonMonitoringState  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  try:
    dmonitoringmodeld.main()
  finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _finalize_devices()


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
