#!/usr/bin/env python3
"""dmonitoringmodeld on a Dragon: the stock loop of selfdrive/modeld, with the driver monitoring model on the NPU."""
import signal

from openpilot.common.realtime import config_realtime_process as _config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import dmonitoringmodeld
from openpilot.selfdrive.npu.hexagon_model import HexagonMonitoringState, finalize_devices, stop_on_signal


def config_realtime_process(cores: int | list[int], priority: int) -> None:
  del cores
  _config_realtime_process(5, priority)


def main():
  signal.signal(signal.SIGTERM, stop_on_signal)
  dmonitoringmodeld.ModelState = HexagonMonitoringState  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  dmonitoringmodeld.config_realtime_process = config_realtime_process  # ty: ignore[invalid-assignment]  # runtime patch pins the NPU monitor to CPU 5
  try:
    dmonitoringmodeld.main()
  finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    finalize_devices()


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
