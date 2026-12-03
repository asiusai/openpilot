import math
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from openpilot.selfdrive.v0.buttond import ButtonAction, DeviceButtons
from openpilot.system.asius.pairing_confirmation import read_confirmation
from openpilot.system.asius.live_lighting import MAX_LED, read_state as live_lighting_state

from openpilot.selfdrive.v0.led_patterns import (BOOT_BRIGHTNESS, MIN_AUTO_BRIGHTNESS, MAX_AUTO_BRIGHTNESS, ORANGE_RGB,
                                                calibration_channels, camera_channels)

STARTUP_GRACE = 30.
OFFROAD_SLEEP_TIMEOUT = 30.
RUNTIME_HZ = 60.
STARTED_AT = time.monotonic()
CAM_LED_RETRY_INTERVAL = 5.
LED_FULL_SCALE_MA = 18.52
CAM_LED_SYSFS_ROOT = Path("/sys/class/leds")
# Read all faults, including those hidden by a higher-priority screen alert.
SYSTEM_FAULT_EVENTS = {
  'cameraMalfunction', 'cameraFrameRate', 'modeldLagging', 'bigModelFailed', 'posenetInvalid',
  'processNotRunning', 'commIssue', 'commIssueAvgFreq', 'selfdrivedLagging', 'controlsMismatch',
  'sensorDataInvalid', 'locationdTemporaryError',
  'paramsdTemporaryError', 'fanMalfunction', 'overheat', 'lowMemory', 'outOfSpace',
  'canError', 'canBusMissing', 'relayMalfunction',
}
CAM_LED_CHANNELS = (
  ("red", 0), ("green", 0), ("blue", 0),
  ("red", 1), ("green", 1), ("blue", 1),
  ("red", 2), ("green", 2), ("blue", 2),
  ("red", 3), ("green", 3), ("blue", 3),
)

Ratekeeper: Any = None
log: Any = None
messaging: Any = None
def _pairing_mode_inactive() -> bool:
  return False


pairing_mode_active: Callable[[], bool] = _pairing_mode_inactive


def cloudlog_exception(message: str) -> None:
  try:
    from openpilot.common.swaglog import cloudlog
    cloudlog.exception(message)
  except Exception as e:
    print(f"{message}: {e}")


@dataclass(frozen=True)
class LedState:
  name: str
  red: int
  green: int
  blue: int


GREEN = LedState("green", 0, 180, 0)
SETUP_PENDING = LedState("setup_pending", 180, 0, 180)
BLUE = LedState("blue", 0, 0, 180)
ORANGE = LedState("orange", *ORANGE_RGB)
RED = LedState("red", 180, 0, 0)
DM_WARNING = LedState("dm_warning", *ORANGE_RGB)
OFF = LedState("off", 0, 0, 0)

WARNING_ALERT_SOUNDS = {
  "warningSoft",
  "warningImmediateSystem",
  "warningImmediateUser",
  "prompt",
  "promptRepeat",
  "promptDistracted",
  "preAlert",
}


def clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


def interp(value: float, x0: float, x1: float, y0: float, y1: float) -> float:
  if x1 == x0:
    return y1
  return y0 + (clamp((value - x0) / (x1 - x0), 0., 1.) * (y1 - y0))


def led_brightness_limit(sm) -> int:
  # RGB LED derating curve: 30 mA at 25 C, falling to 6 mA at 80 C.
  # Full scale is 18.52 mA. The hottest device sensor stands in for LED ambient.
  temp = 80.
  if sm.seen['deviceState'] and sm.alive['deviceState'] and sm.valid['deviceState'] and math.isfinite(sm['deviceState'].maxTempC):
    temp = sm['deviceState'].maxTempC
  return math.floor(min(interp(temp, 25., 80., 30., 6.), LED_FULL_SCALE_MA) * 255 / LED_FULL_SCALE_MA + 1e-6)


def max_brightness(state: LedState, brightness: int = 255) -> LedState:
  peak = max(state.red, state.green, state.blue)
  if peak <= 0:
    return OFF
  brightness = int(clamp(brightness, 0, MAX_AUTO_BRIGHTNESS))
  scale = brightness / peak
  return LedState(
    state.name,
    round(state.red * scale),
    round(state.green * scale),
    round(state.blue * scale),
  )


@dataclass
class CameraLedBoard:
  name: str
  camera_num: int
  initialized: bool = False
  next_retry: float = 0.
  channel_maxima: tuple[int, ...] = ()

  @property
  def channel_paths(self) -> list[Path]:
    return [
      CAM_LED_SYSFS_ROOT / f"asius:cam{self.camera_num}:{color}:{package}"
      for color, package in CAM_LED_CHANNELS
    ]

  def kernel_leds_available(self) -> bool:
    return all((path / "brightness").exists() for path in self.channel_paths)

  def close(self) -> None:
    self.initialized = False

  def init(self) -> None:
    self.channel_maxima = tuple(int((path / "max_brightness").read_text()) for path in self.channel_paths)
    for path in self.channel_paths:
      trigger = path / "trigger"
      if trigger.exists():
        trigger.write_text("none")
    self.initialized = True

  def set_channels(self, channels: list[float]) -> None:
    if len(channels) != len(CAM_LED_CHANNELS):
      raise ValueError(f"expected {len(CAM_LED_CHANNELS)} LED channels, got {len(channels)}")
    if any(not math.isfinite(value) or value < 0 or value > 255 for value in channels):
      raise ValueError("LED channel brightness must be between 0 and 255")
    if not self.initialized:
      self.init()

    for path, value, maximum in zip(self.channel_paths, channels, self.channel_maxima, strict=True):
      (path / "brightness").write_text(str(max(1, round(value * maximum / 255)) if value else 0))

  def set(self, state: LedState) -> None:
    self.set_channels([state.red, state.green, state.blue] * 4)


class CameraLeds:
  def __init__(self) -> None:
    # CAM1 has the same controls in VamOS. Openpilot leaves them untouched.
    self.boards = [
      CameraLedBoard("road", camera_num=2),
      CameraLedBoard("wide", camera_num=3),
    ]
    self.last_state: LedState | None = None
    self.last_channels: dict[int, list[float]] | None = None
    self.last_sent = 0.

  def set(self, state: LedState, force: bool = False, brightness: int = 255) -> None:
    state = max_brightness(state, brightness)
    now = time.monotonic()
    if not force and state == self.last_state and (now - self.last_sent) < 1.0:
      return

    any_success = False
    for board in self.boards:
      if now < board.next_retry:
        continue
      if not board.initialized and not board.kernel_leds_available():
        board.next_retry = now + CAM_LED_RETRY_INTERVAL
        continue
      try:
        board.set(state)
        board.next_retry = 0.
        any_success = True
      except Exception:
        board.next_retry = now + CAM_LED_RETRY_INTERVAL
        cloudlog_exception(f"failed to set {board.name} camera LEDs")
        board.close()

    if any_success:
      self.last_state = state
      self.last_channels = None
      self.last_sent = now

  def set_channels(self, camera_channels: dict[int, list[float]], force: bool = False) -> None:
    now = time.monotonic()
    if not force and camera_channels == self.last_channels and (now - self.last_sent) < 1.0:
      return

    any_success = False
    for board in self.boards:
      channels = camera_channels.get(board.camera_num)
      if channels is None or now < board.next_retry:
        continue
      if not board.initialized and not board.kernel_leds_available():
        board.next_retry = now + CAM_LED_RETRY_INTERVAL
        continue
      try:
        board.set_channels(channels)
        board.next_retry = 0.
        any_success = True
      except Exception:
        board.next_retry = now + CAM_LED_RETRY_INTERVAL
        cloudlog_exception(f"failed to set {board.name} camera LED channels")
        board.close()
    self.last_state = None
    if any_success:
      self.last_channels = camera_channels
      self.last_sent = now

  def clear(self) -> None:
    try:
      self.set(OFF, force=True)
    except Exception:
      cloudlog_exception("failed to clear camera LEDs")
    finally:
      self.last_state = None
      self.last_channels = None
      self.close()

  def close(self) -> None:
    for board in self.boards:
      board.close()


_manager_processes: dict = {"time": None, "processes": {}}


def manager_processes(sm) -> dict[str, tuple[bool, bool]]:
  """Name to (shouldBeRunning, running), parsed once for each managerState message.

  Walking the capnp process list on each 60 Hz loop cost ledd 15 % of a small core.
  """
  mono_time = sm.logMonoTime['managerState']
  if _manager_processes["time"] != mono_time:
    _manager_processes["time"] = mono_time
    _manager_processes["processes"] = {p.name: (p.shouldBeRunning, p.running) for p in sm['managerState'].processes}
  return _manager_processes["processes"]


def manager_failed(sm) -> bool:
  if time.monotonic() - STARTED_AT < STARTUP_GRACE:
    return False
  if (sm.seen['deviceState'] and sm.alive['deviceState'] and sm.valid['deviceState'] and
      sm['deviceState'].started and driving_initializing(sm)):
    return False
  if not sm.seen['managerState']:
    return False

  return any(should_run and not running for name, (should_run, running) in manager_processes(sm).items() if name != "ledd")


def process_should_run(sm, name: str) -> bool:
  if not sm.seen['managerState']:
    return True

  return manager_processes(sm).get(name, (True, False))[0]


def panda_disconnected(sm) -> bool:
  if not process_should_run(sm, "pandad"):
    return False

  if not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return True

  panda_states = sm['pandaStates']
  if len(panda_states) == 0:
    return True

  for panda_state in panda_states:
    if panda_state.pandaType == log.PandaState.PandaType.unknown:
      return True
  return False


def panda_failed(sm) -> bool:
  if time.monotonic() - STARTED_AT < STARTUP_GRACE:
    return False
  if panda_disconnected(sm):
    return False

  for panda_state in sm['pandaStates']:
    if panda_state.faultStatus == log.PandaState.FaultStatus.faultPerm:
      return True
    if len(panda_state.faults) > 0 or panda_state.heartbeatLost:
      return True
  return False


def selfdrive_state_available(sm) -> bool:
  return sm.seen['selfdriveState'] and sm.alive['selfdriveState'] and sm.valid['selfdriveState']


def awaiting_first_selfdrive_state(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  first_message_pending = not sm.seen['selfdriveState'] or getattr(sm, 'recv_time', {}).get('selfdriveState', 0.) < started_at
  return started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and first_message_pending


def driving_initializing(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  initializing_event = (sm.seen['onroadEvents'] and sm.alive['onroadEvents'] and sm.valid['onroadEvents'] and
                        any(str(event.name) == 'selfdriveInitializing' for event in sm['onroadEvents']))
  return (started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and
          (awaiting_first_selfdrive_state(sm) or initializing_event))


def persistent_error(sm) -> bool:
  if (
    sm.seen['deviceState'] and sm.alive['deviceState'] and sm['deviceState'].started and
    not selfdrive_state_available(sm) and not awaiting_first_selfdrive_state(sm)
  ):
    return True
  if sm.seen['deviceState'] and sm.alive['deviceState'] and sm.valid['deviceState']:
    if sm['deviceState'].thermalStatus >= log.DeviceState.ThermalStatus.overheated:
      return True
    if (
      sm['deviceState'].started and
      sm.seen['onroadEvents'] and sm.alive['onroadEvents'] and sm.valid['onroadEvents'] and
      any(str(event.name) in SYSTEM_FAULT_EVENTS for event in sm['onroadEvents'])
    ):
      return True
  if manager_failed(sm) or panda_failed(sm):
    return True
  if time.monotonic() - STARTED_AT < STARTUP_GRACE:
    return False
  return panda_disconnected(sm)


def engaged_warning(sm) -> LedState | None:
  if not selfdrive_state_available(sm):
    return None

  selfdrive_state = sm['selfdriveState']
  if not selfdrive_state.active:
    return None

  dm_alert = selfdrive_state.alertType.split('/')[0] in {
    'driverDistracted1', 'driverDistracted2', 'driverDistracted3',
    'driverUnresponsive1', 'driverUnresponsive2', 'driverUnresponsive3', 'tooDistracted',
  }
  if selfdrive_state.state == log.SelfdriveState.OpenpilotState.softDisabling:
    return RED
  if dm_alert:
    return RED if selfdrive_state.alertStatus == log.SelfdriveState.AlertStatus.critical else DM_WARNING
  if str(selfdrive_state.alertSound) in WARNING_ALERT_SOUNDS:
    return RED
  return None


def calibration_state(sm) -> LedState | None:
  if not sm.seen['extrinsicsCalibration'] or not sm.alive['extrinsicsCalibration'] or not sm.valid['extrinsicsCalibration']:
    return None
  if not sm.seen['deviceState'] or not sm.alive['deviceState'] or not sm.valid['deviceState'] or not sm['deviceState'].started:
    return None
  if sm['extrinsicsCalibration'].calStatus == log.ExtrinsicsCalibration.Status.invalid:
    return RED
  if sm['extrinsicsCalibration'].calStatus != log.ExtrinsicsCalibration.Status.calibrated:
    return ORANGE
  return None


def blinking(state: LedState, now: float | None = None) -> LedState:
  now = time.monotonic() if now is None else now
  return state if int(now * 2) % 2 == 0 else OFF


def camera_led_brightness(sm) -> int:
  service = "wideRoadCameraState"
  if not sm.seen[service] or not sm.alive[service] or not sm.valid[service]:
    return BOOT_BRIGHTNESS

  if not math.isfinite(sm[service].exposureValPercent):
    return BOOT_BRIGHTNESS

  # OS04C10's linear EV percentage includes its full exposure and gain range.
  # Indoor/night scenes can be below 1%, so 100 - EV is not ambient light.
  # Use exposure stops, keeping dim scenes at the minimum. Daylight endpoints
  # are conservative initial tuning and need outdoor validation.
  exposure = sm[service].exposureValPercent
  if exposure < 0.:
    return BOOT_BRIGHTNESS
  dim_ev, bright_ev = .5, .02
  light = math.log2(dim_ev / max(exposure, bright_ev)) / math.log2(dim_ev / bright_ev)
  return round(interp(light, 0., 1., MIN_AUTO_BRIGHTNESS, MAX_AUTO_BRIGHTNESS))


def pairing_led_channels(brightness: int = BOOT_BRIGHTNESS, active: bool | None = None,
                         confirmation: dict | None = None) -> dict[int, list[float]] | None:
  """Pairing lights. The caller reads `active` and `confirmation` at 10 Hz; without them, read them now."""
  if active is None:
    active = pairing_mode_active()
    confirmation = read_confirmation()
  if not active:
    return None

  now = time.monotonic()
  if confirmation and now < confirmation['expires']:
    phase = (now - confirmation['created']) % 2.
    # A slow double pulse distinguishes physical confirmation from discovery.
    state = LedState('pair_confirm', 255, 115, 0) if phase < .25 or .5 <= phase < .75 else OFF
  else:
    state = BLUE if int(now * 2) % 2 == 0 else OFF
  state = max_brightness(state, brightness)
  return camera_channels([[state.red, state.green, state.blue]] * 8)


class OffroadLedSleep:
  def __init__(self) -> None:
    self.offroad_since: float | None = None

  def update(self, sm, now: float, button_pressed: bool = False) -> bool:
    # Require fresh ignition data, including when openpilot cannot start.
    ignition_off = (
      sm.seen['pandaStates'] and sm.alive['pandaStates'] and sm.valid['pandaStates'] and
      len(sm['pandaStates']) > 0 and
      all(p.pandaType != log.PandaState.PandaType.unknown and not p.ignitionLine and not p.ignitionCan
          for p in sm['pandaStates'])
    )
    if not ignition_off:
      self.offroad_since = None
    elif self.offroad_since is None or button_pressed:
      self.offroad_since = now
    return self.offroad_since is not None and now - self.offroad_since >= OFFROAD_SLEEP_TIMEOUT


def led_state(sm, now: float | None = None, setup_complete: bool = True, offroad_asleep: bool = False) -> LedState:
  calibrating = calibration_state(sm)
  if persistent_error(sm) or calibrating == RED:
    return blinking(RED, now) if selfdrive_state_available(sm) and sm['selfdriveState'].active else RED

  if offroad_asleep:
    return OFF

  if not sm.seen['deviceState'] or not sm.alive['deviceState'] or not sm.valid['deviceState'] or not sm['deviceState'].started:
    return BLUE if setup_complete else SETUP_PENDING

  warning = engaged_warning(sm)
  if warning is not None:
    return blinking(warning, now)

  if not setup_complete:
    return SETUP_PENDING

  if calibrating is not None:
    return calibrating

  if selfdrive_state_available(sm) and sm['selfdriveState'].active:
    return GREEN

  return BLUE


def automatic_led_channels(sm, brightness: int, now: float, setup_complete: bool = True,
                           offroad_asleep: bool = False) -> dict[int, list[float]] | None:
  state = led_state(sm, now, setup_complete, offroad_asleep)
  if state in (RED, DM_WARNING, OFF):
    state = max_brightness(state, brightness)
    rgb = [state.red, state.green, state.blue]
    return camera_channels([rgb] * 8)
  if state == ORANGE:
    return calibration_channels(sm['extrinsicsCalibration'].calPerc, brightness)
  return None


def openpilot_ready(sm) -> bool:
  """True when openpilot can show a real state. Until then the OS boot comet stays on the LEDs.

  Offroad: fresh device and Panda states. Onroad: also the first selfdrive state, after initialization.
  """
  if not sm.seen['deviceState'] or not sm.alive['deviceState'] or not sm.valid['deviceState']:
    return False
  if not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return False
  if sm['deviceState'].started:
    return selfdrive_state_available(sm) and not driving_initializing(sm)
  return True


def take_over_leds(sm, now: float, pairing: bool, manual: bool) -> bool:
  """Openpilot takes the LEDs from the OS boot comet once, and keeps them.

  Pairing, manual Live lighting, and faults take over at once. After the startup grace
  openpilot takes over in all cases, so a missing Panda shows red.
  """
  return pairing or manual or openpilot_ready(sm) or persistent_error(sm) or now - STARTED_AT >= STARTUP_GRACE


def live_led_channels(sm, request: dict, limit: int = MAX_LED) -> dict[int, list[float]] | None:
  if not request or not sm.seen['pandaStates'] or not sm.alive['pandaStates'] or not sm.valid['pandaStates']:
    return None
  pandas = [p for p in sm['pandaStates'] if p.pandaType != log.PandaState.PandaType.unknown]
  if not pandas or any(p.ignitionLine or p.ignitionCan for p in pandas):
    return None
  if persistent_error(sm) or calibration_state(sm) == RED:
    return None
  led = request.get('led')
  if not isinstance(led, dict):
    return None
  try:
    brightness = led['brightness']
    color = led['color']
    if type(brightness) is not int or not 0 <= brightness <= MAX_LED or len(color) != 7 or color[0] != '#':
      return None
    brightness = min(brightness, limit)
    rgb: list[float] = [round(int(color[i:i+2], 16) * brightness / 255) for i in (1, 3, 5)]
    return camera_channels([rgb] * 8)
  except (KeyError, TypeError, ValueError):
    return None


def main() -> None:
  led = CameraLeds()

  global Ratekeeper, log, messaging, pairing_mode_active
  from openpilot.common.realtime import Ratekeeper as OpenpilotRatekeeper
  from openpilot.system.asius.pairing_mode import pairing_mode_active as app_pairing_mode_active
  from openpilot.system.asius.onboarding import onboarding_status
  from openpilot.common.params import Params
  params = Params()
  from openpilot.cereal import log as cereal_log, messaging as cereal_messaging
  Ratekeeper = OpenpilotRatekeeper
  log = cereal_log
  messaging = cereal_messaging
  pairing_mode_active = app_pairing_mode_active

  done = False

  def sigterm_handler(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, sigterm_handler)
  signal.signal(signal.SIGTERM, sigterm_handler)

  sm = messaging.SubMaster([
    'deviceState',
    'extrinsicsCalibration',
    'managerState',
    'onroadEvents',
    'pandaStates',
    'selfdriveState',
    'wideRoadCameraState',
  ], ignore_avg_freq=['managerState'])
  rk = Ratekeeper(RUNTIME_HZ)
  # Settings and pairing state change rarely; Params reads cost most of a 60 Hz loop. Read them at 10 Hz.
  live_request = {}
  pairing_active, confirmation, setup_complete = False, None, True
  next_live_read = 0.
  sleep = OffroadLedSleep()
  # Evdev gives each reader its own queue; buttond still handles Bluetooth actions.
  button = DeviceButtons()
  taken_over = False

  while not done:
    sm.update(0)
    now = time.monotonic()
    button_pressed = any(event.action == ButtonAction.CANCEL for event in button.poll(now))
    offroad_asleep = sleep.update(sm, now, button_pressed)
    if time.monotonic() >= next_live_read:
      live_request = live_lighting_state()
      pairing_active = pairing_mode_active()
      confirmation = read_confirmation() if pairing_active else None
      setup_complete = onboarding_status(params)["complete"]
      next_live_read = time.monotonic() + .1
    limit = led_brightness_limit(sm)
    brightness = min(limit, camera_led_brightness(sm))
    pairing_channels = pairing_led_channels(brightness, pairing_active, confirmation)
    if not taken_over:
      manual = live_led_channels(sm, live_request, limit) is not None
      taken_over = take_over_leds(sm, now, pairing_channels is not None, manual)
      if not taken_over:
        # The kernel trigger animates the LEDs. Any write here would stop it.
        rk.keep_time()
        continue
    if pairing_channels is not None:
      led.set_channels(pairing_channels)
    else:
      now = time.monotonic()
      manual_channels = live_led_channels(sm, live_request, limit)
      if manual_channels is not None:
        led.set_channels(manual_channels)
        rk.keep_time()
        continue
      animated_channels = automatic_led_channels(sm, brightness, now, setup_complete, offroad_asleep)
      if animated_channels is not None:
        led.set_channels(animated_channels)
      else:
        led.set(led_state(sm, now, setup_complete, offroad_asleep), brightness=brightness)
    rk.keep_time()

  button.close()
  led.clear()


if __name__ == "__main__":
  main()
