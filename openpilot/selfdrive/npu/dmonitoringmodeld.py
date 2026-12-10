#!/usr/bin/env python3
"""dmonitoringmodeld on a Dragon: the stock loop of selfdrive/modeld, with the driver monitoring model on the NPU."""
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld import dmonitoringmodeld
from openpilot.selfdrive.npu.hexagon_model import HexagonMonitoringState


def main():
  dmonitoringmodeld.ModelState = HexagonMonitoringState  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  dmonitoringmodeld.main()


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    cloudlog.warning('got SIGINT')
