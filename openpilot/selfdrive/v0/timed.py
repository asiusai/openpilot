#!/usr/bin/env python3
"""timed on Asius v0: publishes clocks and syncs GPS time through vamos-clock."""
import datetime
import json
import math
import subprocess
import time
from pathlib import Path
from typing import NoReturn

import openpilot.cereal.messaging as messaging
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.common.time_helpers import MAX_DATE, min_date, system_time_valid

SYNCED_PATH = Path("/run/vamos-time-synced")
CLOCK_STATE_PATH = Path("/run/vamos-clock.json")


def valid_gps_time(sm, service: str) -> datetime.datetime | None:
  if not sm.updated[service] or (time.monotonic() - sm.logMonoTime[service] / 1e9) > 2.0:
    return None
  gps = sm[service]
  if not gps.hasFix:
    return None
  try:
    timestamp = float(gps.unixTimestampMillis)
    if not math.isfinite(timestamp) or timestamp <= 0:
      return None
    gps_time = datetime.datetime.fromtimestamp(timestamp / 1000., datetime.UTC).replace(tzinfo=None)
  except (OverflowError, ValueError, OSError):
    return None
  if gps_time < min_date() or gps_time > MAX_DATE:
    return None
  return gps_time


def set_time(new_time: datetime.datetime, sample_mono: float) -> None:
  try:
    subprocess.run(['sudo', '-n', '/usr/bin/vamos-clock', 'sync', '--source', 'gps',
                    '--unix-ms', str(new_time.replace(tzinfo=datetime.UTC).timestamp() * 1000),
                    '--sample-mono', str(sample_mono)], check=True, timeout=5, capture_output=True)
  except (OSError, subprocess.SubprocessError):
    cloudlog.exception('timed.failed_setting_time')


def main() -> NoReturn:
  params = Params()
  gps_location_service = get_gps_location_service(params)

  pm = messaging.PubMaster(['clocks'])
  sm = messaging.SubMaster([gps_location_service])
  rk = Ratekeeper(1.0, print_delay_threshold=None)
  last_sync = float("-inf")
  while True:
    sm.update(0)

    msg = messaging.new_message('clocks')
    msg.valid = system_time_valid()
    msg.clocks.wallTimeNanos = time.time_ns()
    pm.send('clocks', msg)

    gps_time = valid_gps_time(sm, gps_location_service)
    if gps_time is not None:
      now = time.monotonic()
      try:
        clock_state = json.loads(CLOCK_STATE_PATH.read_text())
        nts_recent = (isinstance(clock_state, dict) and clock_state.get("source") == "nts" and
                      0 <= now - float(clock_state["monotonic"]) < 600)
      except (OSError, ValueError, KeyError, TypeError, OverflowError):
        nts_recent = False
      if not nts_recent:
        gps_unix_s = gps_time.replace(tzinfo=datetime.UTC).timestamp()
        needs_sync = (not SYNCED_PATH.exists() or abs(time.time_ns() / 1e9 - gps_unix_s) >= 0.5 or now - last_sync >= 300.0)
        if needs_sync:
          set_time(gps_time, sm.logMonoTime[gps_location_service] / 1e9)
          last_sync = now

    rk.keep_time()


if __name__ == "__main__":
  main()
