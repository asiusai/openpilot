#!/usr/bin/env python3
import os
import time
import threading
from contextlib import contextmanager

import openpilot.cereal.messaging as messaging

from openpilot.cereal import log
from opendbc.car.structs import car

from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog, ForwardingHandler

from opendbc.car import DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData, CanRecvCallable, CanSendCallable
from opendbc.car.carlog import carlog
from opendbc.car.fw_versions import ObdCallback
from opendbc.car import car_helpers
from opendbc.car.car_helpers import get_car, interfaces
from opendbc.car.vin import VIN_UNKNOWN
from opendbc.car.interfaces import CarInterfaceBase, RadarInterfaceBase
from openpilot.selfdrive.pandad import can_capnp_to_list, can_list_to_can_capnp
from openpilot.selfdrive.car.cruise import VCruiseHelper

REPLAY = "REPLAY" in os.environ

EventName = log.OnroadEvent.EventName

# forward
carlog.addHandler(ForwardingHandler(cloudlog))


def obd_callback(params: Params) -> ObdCallback:
  def set_obd_multiplexing(obd_multiplexing: bool):
    if params.get_bool("ObdMultiplexingEnabled") != obd_multiplexing:
      cloudlog.warning(f"Setting OBD multiplexing to {obd_multiplexing}")
      params.remove("ObdMultiplexingChanged")
      params.put_bool("ObdMultiplexingEnabled", obd_multiplexing, block=True)
      params.get_bool("ObdMultiplexingChanged", block=True)
      cloudlog.warning("OBD multiplexing set successfully")
  return set_obd_multiplexing


def can_comm_callbacks(logcan: messaging.SubSocket, sendcan: messaging.PubSocket) -> tuple[CanRecvCallable, CanSendCallable]:
  def can_recv(wait_for_one: bool = False) -> list[list[CanData]]:
    """
    wait_for_one: wait the normal logcan socket timeout for a CAN packet, may return empty list if nothing comes

    Returns: CAN packets comprised of CanData objects for easy access
    """
    ret = []
    for can in messaging.drain_sock(logcan, wait_for_one=wait_for_one):
      ret.append([CanData(msg.address, msg.dat, msg.src) for msg in can.can])
    return ret

  def can_send(msgs: list[CanData]) -> None:
    sendcan.send(can_list_to_can_capnp(msgs, msgtype='sendcan'))

  return can_recv, can_send


def fw_set(car_fw) -> set[tuple]:
  """Firmware identity of a car: the same for capnp readers and opendbc structs."""
  return {(str(fw.ecu), int(fw.address), int(fw.subAddress), bytes(fw.fwVersion), str(fw.brand), int(fw.bus), bool(fw.logging))
          for fw in car_fw}


@contextmanager
def fingerprint_steps(skip_vin: bool, can_result: tuple | None = None):
  """Change two steps of the opendbc fingerprint and record the CAN survey.

  skip_vin: no VIN query. Some cars never answer it: three tries cost 2.5 s at each start.
  can_result: (platform, fingerprint) of the last car in place of the 2 s CAN message survey.
  """
  record: dict = {}
  get_vin, can_fingerprint = car_helpers.get_vin, car_helpers.can_fingerprint

  def survey(can_recv):
    if can_result is not None:
      return can_result
    record['can'] = can_fingerprint(can_recv)
    return record['can']

  if skip_vin:
    car_helpers.get_vin = lambda *args, **kwargs: (-1, -1, VIN_UNKNOWN)
  car_helpers.can_fingerprint = survey
  try:
    yield record
  finally:
    car_helpers.get_vin, car_helpers.can_fingerprint = get_vin, can_fingerprint


def saved_can_result(params: Params, platform: str) -> tuple | None:
  saved = params.get("CarFingerprintPersistent")
  if not isinstance(saved, dict) or saved.get("platform") != platform:
    return None
  try:
    return platform, {int(bus): {int(address): int(size) for address, size in messages.items()}
                      for bus, messages in saved["fingerprint"].items()}
  except (AttributeError, KeyError, TypeError, ValueError):
    return None


def save_fingerprint(params: Params, platform: str, fingerprint: dict[int, dict[int, int]]) -> None:
  saved = {str(bus): {str(address): size for address, size in messages.items()} for bus, messages in fingerprint.items()}
  params.put("CarFingerprintPersistent", {"platform": platform, "fingerprint": saved})


def save_can_result(params: Params, record: dict, platform: str) -> None:
  if 'can' in record:
    save_fingerprint(params, platform, record['can'][1])


class SavedFingerprintCheck:
  """Check the saved CAN list of a known car against the first 2 s of live CAN.

  A car software update can change the CAN messages without a firmware change of the
  queried ECUs: on a Tesla, the 3-bit steering messages decide dashcamOnly. When the live
  messages give other car parameters, save them and request an onroad cycle: card then
  starts again with the live list.
  """
  PACKETS = 200  # can_fingerprint's limit: about 2 s at 100 Hz

  def __init__(self, platform: str, saved: dict[int, dict[int, int]], car_fw, alpha_long_allowed: bool, is_release: bool):
    self.platform, self.saved, self.car_fw = platform, saved, list(car_fw)
    self.alpha_long_allowed, self.is_release = alpha_long_allowed, is_release
    self.live = gen_empty_fingerprint()
    self.packets = 0

  def add(self, can_list) -> bool:
    """Add CAN packets. True once the check is complete."""
    for _, messages in can_list:
      for address, data, src in messages:
        if src < 128:
          self.live.setdefault(src, {})[address] = len(data)
      self.packets += 1
    return self.packets > self.PACKETS

  def params_differ(self) -> bool:
    CarInterface = interfaces[self.platform]
    get = lambda fingerprint: CarInterface.get_params(self.platform, fingerprint, self.car_fw, self.alpha_long_allowed,  # noqa: E731
                                                      self.is_release, docs=False)
    return get(self.saved).to_dict() != get(self.live).to_dict()


def get_known_car(params: Params, can_callbacks, obd_callback, alpha_long_allowed: bool, is_release: bool,
                  previous) -> tuple[CarInterfaceBase, SavedFingerprintCheck | None] | None:
  """The last car gave no VIN: identify the car by its firmware only, and reuse its CAN messages.

  The result counts only when the firmware equals that of the last car. Then the earlier
  fingerprint also ran without a VIN, from the same firmware and CAN messages. Otherwise
  return None: the caller runs the full query, VIN and CAN survey included.
  """
  if previous is None or previous.brand == "mock" or previous.carVin != VIN_UNKNOWN or len(previous.carFw) == 0:
    return None
  can_result = saved_can_result(params, previous.carFingerprint)
  with fingerprint_steps(skip_vin=True, can_result=can_result) as record:
    CI = get_car(*can_callbacks, obd_callback, alpha_long_allowed, is_release, None)
  if CI.CP.carFingerprint != previous.carFingerprint or fw_set(CI.CP.carFw) != fw_set(previous.carFw):
    cloudlog.warning("firmware differs from the last car: run the full fingerprint")
    return None
  cloudlog.warning(f"known car without VIN, saved CAN messages: {can_result is not None}")
  save_can_result(params, record, CI.CP.carFingerprint)
  if can_result is None:
    return CI, None
  return CI, SavedFingerprintCheck(can_result[0], can_result[1], CI.CP.carFw, alpha_long_allowed, is_release)


class Car:
  CI: CarInterfaceBase
  RI: RadarInterfaceBase
  CP: car.CarParams

  def __init__(self, CI=None, RI=None) -> None:
    self.can_sock = messaging.sub_sock('can', timeout=20)
    self.sm = messaging.SubMaster(['pandaStates', 'carControl', 'onroadEvents'])
    self.pm = messaging.PubMaster(['sendcan', 'carState', 'carParams', 'carOutput', 'radarTracks'])

    self.can_rcv_cum_timeout_counter = 0
    self.fingerprint_check: SavedFingerprintCheck | None = None
    self.controls_ready_pending = False

    self.CC_prev = car.CarControl.new_message()
    self.CS_prev = car.CarState.new_message()
    self.initialized_prev = False

    self.last_actuators_output = structs.CarControl.Actuators()

    self.params = Params()

    self.can_callbacks = can_comm_callbacks(self.can_sock, self.pm.sock['sendcan'])

    is_release = self.params.get_bool("IsReleaseBranch")

    if CI is None:
      # wait for one pandaState and one CAN packet
      print("Waiting for CAN messages...")
      while True:
        can = messaging.recv_one_retry(self.can_sock)
        if len(can.can) > 0:
          break

      alpha_long_allowed = self.params.get_bool("AlphaLongitudinalEnabled")

      cached_params = None
      cached_params_raw = self.params.get("CarParamsCache")
      if cached_params_raw is not None:
        with car.CarParams.from_bytes(cached_params_raw) as _cached_params:
          cached_params = _cached_params

      previous_params = None
      previous_params_raw = self.params.get("CarParamsPersistent")
      if cached_params is None and previous_params_raw is not None:
        with car.CarParams.from_bytes(previous_params_raw) as _previous_params:
          previous_params = _previous_params

      known = get_known_car(self.params, self.can_callbacks, obd_callback(self.params), alpha_long_allowed, is_release, previous_params)
      if known is not None:
        CI, self.fingerprint_check = known
      else:
        with fingerprint_steps(skip_vin=False) as record:
          CI = get_car(*self.can_callbacks, obd_callback(self.params), alpha_long_allowed, is_release, cached_params)
        save_can_result(self.params, record, CI.CP.carFingerprint)
      self.CI = CI
      self.RI = interfaces[self.CI.CP.carFingerprint].RadarInterface(self.CI.CP)
      self.CP = self.CI.CP

      # continue onto next fingerprinting step in pandad
      self.params.put_bool("FirmwareQueryDone", True, block=True)
    else:
      assert RI is not None
      self.CI, self.CP = CI, CI.CP
      self.RI = RI

    self.CP.alternativeExperience = 0
    openpilot_enabled_toggle = self.params.get_bool("OpenpilotEnabledToggle")
    controller_available = self.CI.CC is not None and openpilot_enabled_toggle and not self.CP.dashcamOnly
    self.CP.passive = not controller_available or self.CP.dashcamOnly
    if self.CP.passive:
      safety_config = structs.CarParams.SafetyConfig()
      safety_config.safetyModel = structs.CarParams.SafetyModel.noOutput
      self.CP.safetyConfigs = [safety_config]

    if self.CP.secOcRequired:
      # Copy user key if available
      try:
        with open("/cache/params/SecOCKey") as f:
          user_key = f.readline().strip()
          if len(user_key) == 32:
            self.params.put("SecOCKey", user_key, block=True)
      except Exception:
        pass

      secoc_key = self.params.get("SecOCKey")
      if secoc_key is not None:
        saved_secoc_key = bytes.fromhex(secoc_key.strip())
        if len(saved_secoc_key) == 16:
          self.CP.secOcKeyAvailable = True
          self.CI.CS.secoc_key = saved_secoc_key
          if controller_available:
            self.CI.CC.secoc_key = saved_secoc_key
        else:
          cloudlog.warning("Saved SecOC key is invalid")

    # Write previous route's CarParams
    prev_cp = self.params.get("CarParamsPersistent")
    if prev_cp is not None:
      self.params.put("CarParamsPrevRoute", prev_cp, block=True)

    # Write CarParams for controls and radard
    cp_bytes = self.CP.to_bytes()
    self.params.put("CarParams", cp_bytes, block=True)
    self.params.put("CarParamsCache", cp_bytes)
    self.params.put("CarParamsPersistent", cp_bytes)

    self.v_cruise_helper = VCruiseHelper(self.CP)

    self.is_metric = self.params.get_bool("IsMetric")
    self.initial_cruise_speed = self.params.get("InitialCruiseSpeedKph", return_default=True)

    # card is driven by can recv, expected at 100Hz
    self.rk = Ratekeeper(100, print_delay_threshold=None)

  def state_update(self) -> tuple[car.CarState, structs.RadarDataT | None]:
    """carState update loop, driven by can"""

    can_strs = messaging.drain_sock_raw(self.can_sock, wait_for_one=True)
    can_list = can_capnp_to_list(can_strs)

    if self.fingerprint_check is not None and self.fingerprint_check.add(can_list):
      check, self.fingerprint_check = self.fingerprint_check, None
      if check.params_differ():
        # The Panda is still in noOutput: no engagement was possible with the saved parameters.
        cloudlog.event("card.saved_fingerprint_outdated", platform=check.platform, error=True)
        save_fingerprint(self.params, check.platform, check.live)
        self.params.put_bool("OnroadCycleRequested", True)
      elif self.controls_ready_pending:
        self.controls_ready_pending = False
        self.params.put_bool("ControlsReady", True)

    # Update carState from CAN
    CS = self.CI.update(can_list)

    # Update radar tracks from CAN
    RD: structs.RadarDataT | None = self.RI.update(can_list)

    self.sm.update(0)

    can_rcv_valid = len(can_strs) > 0

    # Check for CAN timeout
    if not can_rcv_valid:
      self.can_rcv_cum_timeout_counter += 1

    if can_rcv_valid and REPLAY:
      self.can_log_mono_time = messaging.log_from_bytes(can_strs[0]).logMonoTime

    self.v_cruise_helper.update_v_cruise(CS, self.sm['carControl'].enabled, self.is_metric)
    if self.sm['carControl'].enabled and not self.CC_prev.enabled:
      # Use CarState w/ buttons from the step selfdrived enables on
      self.v_cruise_helper.initialize_v_cruise(self.CS_prev, self.initial_cruise_speed)

    # TODO: mirror the carState.cruiseState struct?
    CS.vCruise = float(self.v_cruise_helper.v_cruise_kph)
    CS.vCruiseCluster = float(self.v_cruise_helper.v_cruise_cluster_kph)

    return CS, RD

  def state_publish(self, CS: car.CarState, RD: structs.RadarDataT | None):
    """carState and carParams publish loop"""

    # carParams - logged every 50 seconds (> 1 per segment)
    if self.sm.frame % int(50. / DT_CTRL) == 0:
      cp_send = messaging.new_message('carParams')
      cp_send.valid = True
      cp_send.carParams = self.CP
      self.pm.send('carParams', cp_send)

    # publish new carOutput
    co_send = messaging.new_message('carOutput')
    co_send.valid = self.sm.all_checks(['carControl'])
    co_send.carOutput.actuatorsOutput = self.last_actuators_output
    self.pm.send('carOutput', co_send)

    # kick off controlsd step while we actuate the latest carControl packet
    cs_send = messaging.new_message('carState')
    cs_send.valid = CS.canValid
    cs_send.carState = CS
    cs_send.carState.canErrorCounter = self.can_rcv_cum_timeout_counter
    cs_send.carState.cumLagMs = -self.rk.remaining * 1000.
    self.pm.send('carState', cs_send)

    if RD is not None:
      tracks_msg = messaging.new_message('radarTracks')
      # only CAN errors are invalid like carState, selfdrived handles the radar's own errors
      tracks_msg.valid = not RD.errors.canError
      tracks_msg.radarTracks = RD
      self.pm.send('radarTracks', tracks_msg)

  def controls_update(self, CS: car.CarState, CC: car.CarControl):
    """control update loop, driven by carControl"""

    if not self.initialized_prev:
      # Initialize CarInterface, once controls are ready
      # TODO: this can make us miss at least a few cycles when doing an ECU knockout
      self.CI.init(self.CP, *self.can_callbacks)
      # signal pandad to switch to car safety mode. With a saved CAN list, only after the live
      # check has confirmed the car parameters: until then the Panda stays in noOutput.
      if self.fingerprint_check is None:
        self.params.put_bool("ControlsReady", True)
      else:
        self.controls_ready_pending = True

    if self.sm.all_alive(['carControl']):
      # send car controls over can
      now_nanos = self.can_log_mono_time if REPLAY else int(time.monotonic() * 1e9)
      self.last_actuators_output, can_sends = self.CI.apply(CC, now_nanos)
      self.pm.send('sendcan', can_list_to_can_capnp(can_sends, msgtype='sendcan', valid=CS.canValid))

      self.CC_prev = CC

  def step(self):
    CS, RD = self.state_update()

    self.state_publish(CS, RD)

    initialized = (not any(e.name == EventName.selfdriveInitializing for e in self.sm['onroadEvents']) and
                   self.sm.seen['onroadEvents'])
    if not self.CP.passive and initialized:
      self.controls_update(CS, self.sm['carControl'])

    self.initialized_prev = initialized
    self.CS_prev = CS

  def params_thread(self, evt):
    while not evt.is_set():
      self.is_metric = self.params.get_bool("IsMetric")
      self.initial_cruise_speed = self.params.get("InitialCruiseSpeedKph", return_default=True)
      time.sleep(0.1)

  def card_thread(self):
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e, ))
    try:
      t.start()
      while True:
        self.step()
        self.rk.monitor_time()
    finally:
      e.set()
      t.join()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  car = Car()
  car.card_thread()


if __name__ == "__main__":
  main()
