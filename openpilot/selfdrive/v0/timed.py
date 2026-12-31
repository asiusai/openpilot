#!/usr/bin/env python3
"""timed on Asius v0: publishes clocks and syncs GPS time through vamos-clock."""
import datetime
import subprocess
import time
from typing import NoReturn

import openpilot.cereal.messaging as messaging
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.common.time_helpers import MAX_DATE, min_date, system_time_valid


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
  while True:
    sm.update(1000)

    msg = messaging.new_message('clocks')
    msg.valid = system_time_valid()
    msg.clocks.wallTimeNanos = time.time_ns()
    pm.send('clocks', msg)

    gps = sm[gps_location_service]
    gps_time = datetime.datetime.fromtimestamp(gps.unixTimestampMillis / 1000., datetime.UTC).replace(tzinfo=None)
    if not sm.updated[gps_location_service] or (time.monotonic() - sm.logMonoTime[gps_location_service] / 1e9) > 2.0:
      continue
    if not gps.hasFix:
      continue
    if gps_time < min_date() or gps_time > MAX_DATE:
      continue

    set_time(gps_time, sm.logMonoTime[gps_location_service] / 1e9)
    time.sleep(10)


if __name__ == "__main__":
  main()
