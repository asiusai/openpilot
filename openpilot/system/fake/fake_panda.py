#!/usr/bin/env python3
"""Fake pandad: publishes pandaStates (10 Hz), peripheralState (2 Hz), and can (100 Hz)."""
from __future__ import annotations

import signal
import time

from openpilot.cereal import log, messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.system.fake.state import STATE_FILE, StateWatcher, load_state, save_state, sync_calibration_params, sync_car_params


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  if not STATE_FILE.exists():
    save_state(load_state())

  pm = messaging.PubMaster(["pandaStates", "peripheralState", "can"])
  watcher = StateWatcher()
  rk = Ratekeeper(100, print_delay_threshold=None)
  started = time.monotonic()
  last_fingerprint: str | None = None
  last_calibration: tuple[str, float, float] | None = None
  frame = 0

  while not done:
    now = time.monotonic()
    st = watcher.get(now)
    p = st["panda"]
    c = st["car"]
    cal = st["calibration"]

    if c["fingerprint"] != last_fingerprint:
      last_fingerprint = c["fingerprint"]
      try:
        sync_car_params(c["fingerprint"], c.get("brand"), bool(c.get("not_car")))
      except Exception:
        pass

    cal_key = (str(cal["status"]), float(cal["percent"]), float(cal["height"]))
    if cal_key != last_calibration:
      last_calibration = cal_key
      try:
        sync_calibration_params(*cal_key)
      except Exception:
        pass

    if frame % 10 == 0:
      if p["connected"]:
        msg = messaging.new_message("pandaStates", 1, valid=True)
        ps = msg.pandaStates[0]
        ps.pandaType = p["type"]
        ps.ignitionLine = bool(p["ignition_line"])
        ps.ignitionCan = bool(p["ignition_can"])
        ps.controlsAllowed = bool(p["controls_allowed"])
        ps.safetyModel = p["safety_model"]
        ps.faultStatus = p["fault_status"]
        ps.voltage = int(p["voltage_mv"])
        ps.current = int(p["current_ma"])
        ps.fanPower = int(p["fan_power"])
        ps.heartbeatLost = bool(p["heartbeat_lost"])
        ps.uptime = int(now - started)
        pm.send("pandaStates", msg)
      else:
        msg = messaging.new_message("pandaStates", 0, valid=True)
        pm.send("pandaStates", msg)

    if frame % 50 == 0:
      msg = messaging.new_message("peripheralState", valid=True)
      per = msg.peripheralState
      per.pandaType = p["type"] if p["connected"] else log.PandaState.PandaType.unknown
      per.voltage = int(p["voltage_mv"]) if p["connected"] else 0
      per.current = int(p["current_ma"]) if p["connected"] else 0
      per.fanSpeedRpm = int(p["fan_power"]) * 55 if p["connected"] else 0
      pm.send("peripheralState", msg)

    if p["connected"]:
      can_msg = messaging.new_message("can", 0, valid=bool(c["can_valid"]))
      pm.send("can", can_msg)

    frame += 1
    rk.keep_time()


if __name__ == "__main__":
  main()
