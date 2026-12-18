#!/usr/bin/env python3
"""Fake sensord + micd: publishes IMU (104 Hz) and soundPressure (10 Hz)."""
from __future__ import annotations

import signal
import time

from openpilot.cereal import messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.system.fake.state import StateWatcher


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  pm = messaging.PubMaster(["accelerometer", "gyroscope", "soundPressure"])
  watcher = StateWatcher()
  rk = Ratekeeper(104, print_delay_threshold=None)
  frame = 0

  while not done:
    now = time.monotonic()
    ts = time.monotonic_ns()
    st = watcher.get(now)
    sen = st["sensors"]

    if sen.get("enabled", True):
      acc = messaging.new_message("accelerometer", valid=True)
      acc.accelerometer.timestamp = ts
      acc.accelerometer.init("acceleration").v = [0.0, 0.0, float(sen.get("accel_z", 9.81))]
      pm.send("accelerometer", acc)

      gyro = messaging.new_message("gyroscope", valid=True)
      gyro.gyroscope.timestamp = ts
      gyro.gyroscope.init("gyro").v = [0.0, 0.0, 0.0]
      pm.send("gyroscope", gyro)

    if frame % 10 == 0:
      sp = messaging.new_message("soundPressure", valid=True)
      db = float(st["mic"].get("db", 40.0))
      sp.soundPressure.soundPressureWeightedDb = db
      pm.send("soundPressure", sp)

    frame += 1
    rk.keep_time()


if __name__ == "__main__":
  main()
