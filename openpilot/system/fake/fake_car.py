#!/usr/bin/env python3
"""Fake car, selfdrive, driver monitoring, calibration, and model messages."""
from __future__ import annotations

import signal
import time

from openpilot.cereal import messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.system.fake.state import StateWatcher, sync_car_params


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  pm = messaging.PubMaster([
    "carState",
    "carParams",
    "carControl",
    "carOutput",
    "controlsState",
    "selfdriveState",
    "onroadEvents",
    "extrinsicsCalibration",
  ])
  watcher = StateWatcher()
  rk = Ratekeeper(100, print_delay_threshold=None)
  last_fingerprint: str | None = None
  frame = 0

  while not done:
    now = time.monotonic()
    st = watcher.get(now)
    c = st["car"]
    sd = st["selfdrive"]
    cal = st["calibration"]
    p = st["panda"]
    onroad = bool(p["connected"] and (p["ignition_line"] or p["ignition_can"]))

    if c["fingerprint"] != last_fingerprint:
      last_fingerprint = c["fingerprint"]
      try:
        sync_car_params(c["fingerprint"], c.get("brand"), bool(c.get("not_car")))
      except Exception:
        pass

    if frame % 25 == 0:
      em = messaging.new_message("extrinsicsCalibration", valid=True)
      em.extrinsicsCalibration.calStatus = cal["status"]
      em.extrinsicsCalibration.calPerc = int(round(float(cal["percent"])))
      em.extrinsicsCalibration.height = [float(cal["height"])]
      em.extrinsicsCalibration.rpyCalib = [0.0, 0.0, 0.0]
      em.extrinsicsCalibration.wideFromDeviceEuler = [0.0, 0.0, 0.0]
      pm.send("extrinsicsCalibration", em)

    if onroad:
      v_ego = float(c["speed_kph"]) / 3.6
      cruise_kph = float(c["cruise_kph"])
      cs = messaging.new_message("carState", valid=bool(c["can_valid"]))
      cs.carState.vEgo = v_ego
      cs.carState.vEgoRaw = v_ego
      cs.carState.vEgoCluster = v_ego
      cs.carState.vCruise = cruise_kph
      cs.carState.vCruiseCluster = cruise_kph
      cs.carState.gearShifter = c["gear"]
      cs.carState.canValid = bool(c["can_valid"])
      cs.carState.standstill = v_ego < 0.1
      cs.carState.gasPressed = bool(c["gas_pressed"])
      cs.carState.brakePressed = bool(c["brake_pressed"])
      cs.carState.steeringPressed = bool(c["steering_pressed"])
      cs.carState.steeringTorque = float(c["steering_torque"])
      cs.carState.leftBlinker = bool(c["left_blinker"])
      cs.carState.rightBlinker = bool(c["right_blinker"])
      cs.carState.doorOpen = bool(c["door_open"])
      cs.carState.seatbeltUnlatched = bool(c["seatbelt_unlatched"])
      cs.carState.cruiseState.enabled = bool(sd["enabled"])
      cs.carState.cruiseState.available = bool(sd["engageable"])
      cs.carState.cruiseState.speed = cruise_kph / 3.6
      cs.carState.cruiseState.speedCluster = cruise_kph / 3.6
      pm.send("carState", cs)

      cc = messaging.new_message("carControl", valid=True)
      cc.carControl.enabled = bool(sd["enabled"])
      cc.carControl.latActive = bool(sd["active"])
      cc.carControl.longActive = bool(sd["active"])
      cc.carControl.actuators.torque = float(c["steering_torque"])
      pm.send("carControl", cc)

      co = messaging.new_message("carOutput", valid=True)
      co.carOutput.actuatorsOutput.torque = float(c["steering_torque"])
      pm.send("carOutput", co)

      cts = messaging.new_message("controlsState", valid=True)
      cts.controlsState.curvature = 0.0
      pm.send("controlsState", cts)

      ssm = messaging.new_message("selfdriveState", valid=True)
      s = ssm.selfdriveState
      s.enabled = bool(sd["enabled"])
      s.active = bool(sd["active"])
      s.engageable = bool(sd["engageable"])
      s.state = sd["state"]
      s.alertText1 = str(sd["alert_text1"])
      s.alertText2 = str(sd["alert_text2"])
      try:
        s.alertStatus = sd["alert_status"]
      except (AttributeError, ValueError, RuntimeError):
        s.alertStatus = "userPrompt"
      try:
        s.alertSize = sd["alert_size"]
      except (AttributeError, ValueError, RuntimeError):
        s.alertSize = "mid"
      s.alertType = str(sd["alert_type"])
      sound_until = float(sd.get("sound_until", 0.0))
      if sound_until > 0.0 and now > sound_until and s.alertSize == "none":
        s.alertSound = "none"
      else:
        try:
          s.alertSound = sd["alert_sound"]
        except (AttributeError, ValueError, RuntimeError):
          s.alertSound = "none"
      pm.send("selfdriveState", ssm)

      if frame % 5 == 0:
        events = list(sd.get("events") or [])
        evm = messaging.new_message("onroadEvents", len(events), valid=True)
        for i, ev_name in enumerate(events):
          evm.onroadEvents[i].name = ev_name
          evm.onroadEvents[i].enable = False
          evm.onroadEvents[i].warning = True
        pm.send("onroadEvents", evm)

      if frame % 100 == 0:
        cpm = messaging.new_message("carParams", valid=True)
        cpm.carParams.carFingerprint = c["fingerprint"]
        cpm.carParams.brand = c.get("brand") or "tesla"
        cpm.carParams.notCar = bool(c.get("not_car"))
        cpm.carParams.maxLateralAccel = 3.0
        pm.send("carParams", cpm)

    frame += 1
    rk.keep_time()


if __name__ == "__main__":
  main()
