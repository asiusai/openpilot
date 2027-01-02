#!/usr/bin/env python3
"""timed on Asius v0: publishes clocks at 1 Hz (VamOS gnssd and vamos-clock own clock sync)."""
import time
from typing import NoReturn

import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.common.time_helpers import system_time_valid


def build_clocks_msg():
  msg = messaging.new_message('clocks')
  msg.valid = system_time_valid()
  msg.clocks.wallTimeNanos = time.time_ns()
  return msg


def main() -> NoReturn:
  pm = messaging.PubMaster(['clocks'])
  rk = Ratekeeper(1.0, print_delay_threshold=None)
  while True:
    pm.send('clocks', build_clocks_msg())
    rk.keep_time()


if __name__ == "__main__":
  main()
