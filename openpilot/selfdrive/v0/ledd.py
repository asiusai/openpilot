import fcntl
import glob
import math
import os
import signal
import stat
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from openpilot.system.asius.live_lighting import MAX_LED, read_state as live_lighting_state

from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.pairing_confirmation import read_confirmation, send_button

STARTUP_GRACE = 30.
OFFROAD_SLEEP_TIMEOUT = 30.
RUNTIME_HZ = 60.
STARTED_AT = time.monotonic()
CAM_LED_RETRY_INTERVAL = 5.
LED_FULL_SCALE_MA = 18.52
CAM_LED_SYSFS_ROOT = Path("/sys/class/leds")
CAM_LED_CHANNELS = tuple((color, package) for package in range(4) for color in ("red", "green", "blue"))
ORANGE_RGB = (255, 32, 0)
BOOT_BRIGHTNESS = 5  # Default before camera exposure is available.
MIN_AUTO_BRIGHTNESS = 5  # Approximately 2%.
MAX_AUTO_BRIGHTNESS = 127  # 50%, rounded down to stay within the cap.
# Read all faults, including those hidden by a higher-priority screen alert.
SYSTEM_FAULT_EVENTS = {
  'cameraMalfunction', 'cameraFrameRate', 'modeldLagging', 'bigModelFailed', 'posenetInvalid',
  'processNotRunning', 'commIssue', 'commIssueAvgFreq', 'selfdrivedLagging', 'controlsMismatch',
  'sensorDataInvalid', 'locationdTemporaryError',
  'paramsdTemporaryError', 'fanMalfunction', 'overheat', 'lowMemory', 'outOfSpace',
  'canError', 'canBusMissing', 'relayMalfunction',
}
WARNING_ALERT_SOUNDS = {"warningSoft", "warningImmediateSystem", "warningImmediateUser", "prompt", "promptRepeat",
                        "promptDistracted", "preAlert"}

EV_KEY = 0x01
KEY_PROG1 = 148
KEY_RELEASED = 0
KEY_PRESSED = 1
PAIR_HOLD_SECONDS = 3.
BUTTON_RECONNECT_SECONDS = 5.
INPUT_EVENT = struct.Struct("@llHHI")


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


def clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


def interp(value: float, x0: float, x1: float, y0: float, y1: float) -> float:
  return y0 + (clamp((value - x0) / (x1 - x0), 0., 1.) * (y1 - y0))


def fresh(sm, service: str) -> bool:
  return sm.seen[service] and sm.alive[service] and sm.valid[service]


def led_brightness_limit(sm) -> int:
  # RGB LED derating curve: 30 mA at 25 C, falling to 6 mA at 80 C.
  # Full scale is 18.52 mA. The hottest device sensor stands in for LED ambient.
  temp = 80.
  if fresh(sm, 'deviceState') and math.isfinite(sm['deviceState'].maxTempC):
    temp = sm['deviceState'].maxTempC
  return math.floor(min(interp(temp, 25., 80., 30., 6.), LED_FULL_SCALE_MA) * 255 / LED_FULL_SCALE_MA + 1e-6)


# LEDs 1-8 run left to right facing the light windows, opposite to the board/package numbering.
def camera_channels(colors: list[list[float]]) -> dict[int, list[float]]:
  channels = [channel for color in reversed(colors) for channel in color]
  return {2: channels[:12], 3: channels[12:]}


def uniform_channels(state: LedState, brightness: int) -> dict[int, list[float]]:
  # All LEDs in one color, the brightest channel at brightness (at most MAX_AUTO_BRIGHTNESS).
  peak = max(state.red, state.green, state.blue)
  scale = int(clamp(brightness, 0, MAX_AUTO_BRIGHTNESS)) / peak if peak > 0 else 0.
  return camera_channels([[round(state.red * scale), round(state.green * scale), round(state.blue * scale)]] * 8)


def calibration_channels(percent: float, brightness: int) -> dict[int, list[float]]:
  brightness = max(0, min(MAX_AUTO_BRIGHTNESS, brightness))
  percent = clamp(percent, 0., 100.) if math.isfinite(percent) else 0.
  # LED 1 always shows calibration; float levels keep the orange ratio (integer rounding erased green).
  levels = [1.] + [clamp(percent / 12.5 - i, 0., 1.) for i in range(1, 8)]
  return camera_channels([[channel * level * brightness / 255. for channel in ORANGE_RGB] for level in levels])


@dataclass
class CameraLedBoard:
  name: str
  camera_num: int
  initialized: bool = False
  next_retry: float = 0.
  channel_maxima: tuple[int, ...] = ()

  @property
  def channel_paths(self) -> list[Path]:
    return [CAM_LED_SYSFS_ROOT / f"asius:cam{self.camera_num}:{color}:{package}" for color, package in CAM_LED_CHANNELS]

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
    if not self.initialized:
      self.init()

    for path, value, maximum in zip(self.channel_paths, channels, self.channel_maxima, strict=True):
      (path / "brightness").write_text(str(max(1, round(value * maximum / 255)) if value else 0))


class CameraLeds:
  def __init__(self) -> None:
    # CAM1 has the same controls in VamOS. Openpilot leaves them untouched.
    self.boards = [CameraLedBoard("road", camera_num=2), CameraLedBoard("wide", camera_num=3)]
    self.last_channels: dict[int, list[float]] | None = None
    self.last_sent = 0.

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
        cloudlog.exception(f"failed to set {board.name} camera LED channels")
        board.close()
    if any_success:
      self.last_channels = camera_channels
      self.last_sent = now


_manager_processes: dict = {"time": None, "processes": {}}


def manager_processes(sm) -> dict[str, tuple[bool, bool]]:
  # Name to (shouldBeRunning, running). Parse once per managerState message: per-loop parsing cost 15 % of a small core.
  mono_time = sm.logMonoTime['managerState']
  if _manager_processes["time"] != mono_time:
    _manager_processes["time"] = mono_time
    _manager_processes["processes"] = {p.name: (p.shouldBeRunning, p.running) for p in sm['managerState'].processes}
  return _manager_processes["processes"]


def manager_failed(sm) -> bool:
  if not sm.seen['managerState'] or (fresh(sm, 'deviceState') and sm['deviceState'].started and driving_initializing(sm)):
    return False
  return any(should_run and not running for name, (should_run, running) in manager_processes(sm).items() if name != "ledd")


def panda_disconnected(sm) -> bool:
  if sm.seen['managerState'] and not manager_processes(sm).get("pandad", (True, False))[0]:
    return False
  return (not sm.seen['pandaStates'] or not sm.alive['pandaStates'] or len(sm['pandaStates']) == 0 or
          any(p.pandaType == log.PandaState.PandaType.unknown for p in sm['pandaStates']))


def panda_failed(sm) -> bool:
  return panda_disconnected(sm) or any(p.faultStatus == log.PandaState.FaultStatus.faultPerm or len(p.faults) > 0 or p.heartbeatLost
                                       for p in sm['pandaStates'])


def awaiting_first_selfdrive_state(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  first_message_pending = not sm.seen['selfdriveState'] or getattr(sm, 'recv_time', {}).get('selfdriveState', 0.) < started_at
  return started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and first_message_pending


def driving_initializing(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  initializing_event = fresh(sm, 'onroadEvents') and any(str(event.name) == 'selfdriveInitializing' for event in sm['onroadEvents'])
  return started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and (awaiting_first_selfdrive_state(sm) or initializing_event)


def persistent_error(sm) -> bool:
  if (sm.seen['deviceState'] and sm.alive['deviceState'] and sm['deviceState'].started and
      not fresh(sm, 'selfdriveState') and not awaiting_first_selfdrive_state(sm)):
    return True
  if fresh(sm, 'deviceState'):
    if sm['deviceState'].thermalStatus >= log.DeviceState.ThermalStatus.overheated:
      return True
    if sm['deviceState'].started and fresh(sm, 'onroadEvents') and any(str(event.name) in SYSTEM_FAULT_EVENTS for event in sm['onroadEvents']):
      return True
  if time.monotonic() - STARTED_AT < STARTUP_GRACE:
    return False
  return manager_failed(sm) or panda_failed(sm)


def engaged_warning(sm) -> LedState | None:
  if not fresh(sm, 'selfdriveState') or not sm['selfdriveState'].active:
    return None

  selfdrive_state = sm['selfdriveState']
  if selfdrive_state.state == log.SelfdriveState.OpenpilotState.softDisabling:
    return RED
  if selfdrive_state.alertType.startswith(('driverDistracted', 'driverUnresponsive', 'tooDistracted')):
    return RED if selfdrive_state.alertStatus == log.SelfdriveState.AlertStatus.critical else DM_WARNING
  return RED if str(selfdrive_state.alertSound) in WARNING_ALERT_SOUNDS else None


def calibration_state(sm) -> LedState | None:
  if not fresh(sm, 'extrinsicsCalibration') or not fresh(sm, 'deviceState') or not sm['deviceState'].started:
    return None
  if sm['extrinsicsCalibration'].calStatus == log.ExtrinsicsCalibration.Status.invalid:
    return RED
  if sm['extrinsicsCalibration'].calStatus != log.ExtrinsicsCalibration.Status.calibrated:
    return ORANGE
  return None


def blinking(state: LedState, now: float) -> LedState:
  return state if int(now * 2) % 2 == 0 else OFF


def camera_led_brightness(sm) -> int:
  service = "wideRoadCameraState"
  if not fresh(sm, service):
    return BOOT_BRIGHTNESS
  exposure = sm[service].exposureValPercent
  if not math.isfinite(exposure) or exposure < 0.:
    return BOOT_BRIGHTNESS

  # OS04C10 EV % spans full exposure and gain; dim scenes read below 1 %, so use exposure stops, not 100 - EV.
  # Daylight endpoints are initial tuning and need outdoor validation.
  dim_ev, bright_ev = .5, .02
  light = math.log2(dim_ev / max(exposure, bright_ev)) / math.log2(dim_ev / bright_ev)
  return round(interp(light, 0., 1., MIN_AUTO_BRIGHTNESS, MAX_AUTO_BRIGHTNESS))


def pairing_led_channels(brightness: int, active: bool, confirmation: dict | None) -> dict[int, list[float]] | None:
  if not active:
    return None

  now = time.monotonic()
  if confirmation and now < confirmation['expires']:
    phase = (now - confirmation['created']) % 2.
    # A slow double pulse distinguishes physical confirmation from discovery.
    state = LedState('pair_confirm', 255, 115, 0) if phase < .25 or .5 <= phase < .75 else OFF
  else:
    state = blinking(BLUE, now)
  return uniform_channels(state, brightness)


@dataclass(frozen=True)
class ButtonEvent:
  action: str  # 'hold' or 'press', as bluetoothd expects them
  started: float


def find_button_keys() -> list[str]:
  paths = []
  for name_path in sorted(glob.glob("/sys/class/input/event*/device/name")):
    try:
      with open(name_path, encoding="utf-8") as f:
        if f.read().strip() in ("gpio-keys", "pmic_pwrkey"):
          paths.append(f"/dev/input/{name_path.split('/')[-3]}")
    except OSError:
      continue
  return paths


@dataclass
class InputButton:
  event_device: str
  fd: int | None = None
  pressed_at: float | None = None
  hold_sent: bool = False
  next_retry: float = 0.
  pending: bytes = b""

  def connect(self, now: float) -> bool:
    if self.fd is not None:
      return True
    if now < self.next_retry:
      return False

    try:
      self.fd = os.open(self.event_device, os.O_RDONLY | os.O_NONBLOCK)
      if stat.S_ISCHR(os.fstat(self.fd).st_mode):
        # EVIOCSCLOCKID: use event timestamps, including releases queued during a stall.
        fcntl.ioctl(self.fd, 0x400445a0, struct.pack('i', time.CLOCK_MONOTONIC))
      return True
    except OSError:
      self.close()
      self.next_retry = now + BUTTON_RECONNECT_SECONDS
      return False

  def close(self) -> None:
    if self.fd is not None:
      os.close(self.fd)
      self.fd = None
    self.pressed_at = None
    self.hold_sent = False
    self.pending = b""

  def _long_hold(self, now: float) -> list[ButtonEvent]:
    if self.pressed_at is not None and not self.hold_sent and now - self.pressed_at >= PAIR_HOLD_SECONDS:
      self.hold_sent = True
      return [ButtonEvent('hold', self.pressed_at)]
    return []

  def poll(self, now: float) -> list[ButtonEvent]:
    fd = self.fd if self.connect(now) else None
    if fd is None:
      return []

    try:
      while True:
        chunk = os.read(fd, INPUT_EVENT.size * 16)
        if not chunk:
          self.close()
          break
        self.pending += chunk
    except BlockingIOError:
      pass
    except OSError:
      self.close()
      return []

    actions: list[ButtonEvent] = []
    complete = len(self.pending) - (len(self.pending) % INPUT_EVENT.size)
    for offset in range(0, complete, INPUT_EVENT.size):
      seconds, micros, event_type, code, value = INPUT_EVENT.unpack_from(self.pending, offset)
      event_time = seconds + micros / 1e6 if seconds or micros else now
      if event_type != EV_KEY or code != KEY_PROG1:
        continue

      if value == KEY_PRESSED and self.pressed_at is None:
        self.pressed_at = event_time
        self.hold_sent = False
      elif value == KEY_RELEASED and self.pressed_at is not None:
        actions.extend(self._long_hold(event_time))
        if not self.hold_sent:
          actions.append(ButtonEvent('press', self.pressed_at))
        self.pressed_at = None
        self.hold_sent = False

    self.pending = self.pending[complete:]
    actions.extend(self._long_hold(now))
    return actions


@dataclass
class DeviceButtons:
  buttons: dict[str, InputButton] = field(default_factory=dict)
  next_scan: float = 0.

  def poll(self, now: float) -> list[ButtonEvent]:
    if now >= self.next_scan:
      paths = find_button_keys()
      for path in self.buttons.keys() - set(paths):
        self.buttons.pop(path).close()
      for path in paths:
        if path not in self.buttons:
          self.buttons[path] = InputButton(path)
      self.next_scan = now + BUTTON_RECONNECT_SECONDS
    # Each physical button keeps its own hold timer and release state.
    return sorted((event for button in self.buttons.values() for event in button.poll(now)), key=lambda event: event.started)

  def close(self) -> None:
    for button in self.buttons.values():
      button.close()


class OffroadLedSleep:
  def __init__(self) -> None:
    self.offroad_since: float | None = None

  def update(self, sm, now: float, button_pressed: bool) -> bool:
    # Require fresh ignition data, including when openpilot cannot start.
    ignition_off = (fresh(sm, 'pandaStates') and len(sm['pandaStates']) > 0 and
                    all(p.pandaType != log.PandaState.PandaType.unknown and not p.ignitionLine and not p.ignitionCan for p in sm['pandaStates']))
    if not ignition_off:
      self.offroad_since = None
    elif self.offroad_since is None or button_pressed:
      self.offroad_since = now
    return self.offroad_since is not None and now - self.offroad_since >= OFFROAD_SLEEP_TIMEOUT


def led_state(sm, now: float, setup_complete: bool, offroad_asleep: bool) -> LedState:
  engaged = fresh(sm, 'selfdriveState') and sm['selfdriveState'].active
  calibrating = calibration_state(sm)
  if persistent_error(sm) or calibrating == RED:
    return blinking(RED, now) if engaged else RED

  if offroad_asleep:
    return OFF

  if not fresh(sm, 'deviceState') or not sm['deviceState'].started:
    return BLUE if setup_complete else SETUP_PENDING

  warning = engaged_warning(sm)
  if warning is not None:
    return blinking(warning, now)

  if not setup_complete:
    return SETUP_PENDING

  if calibrating is not None:
    return calibrating

  return GREEN if engaged else BLUE


def automatic_led_channels(sm, brightness: int, now: float, setup_complete: bool, offroad_asleep: bool) -> dict[int, list[float]]:
  state = led_state(sm, now, setup_complete, offroad_asleep)
  if state == ORANGE:
    return calibration_channels(sm['extrinsicsCalibration'].calPerc, brightness)
  return uniform_channels(state, brightness)


def openpilot_ready(sm) -> bool:
  """Fresh device and Panda states; onroad also the first selfdrive state after initialization."""
  if not fresh(sm, 'deviceState') or not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return False
  return not sm['deviceState'].started or (fresh(sm, 'selfdriveState') and not driving_initializing(sm))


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
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.common.realtime import Ratekeeper
  from openpilot.system.asius.onboarding import onboarding_status
  from openpilot.system.asius.pairing_mode import pairing_mode_active

  done = False

  def sigterm_handler(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, sigterm_handler)
  signal.signal(signal.SIGTERM, sigterm_handler)

  params = Params()
  led = CameraLeds()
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
  button = DeviceButtons()
  taken_over = False

  while not done:
    sm.update(0)
    now = time.monotonic()
    # Forward button actions to bluetoothd at once, also during the boot comet.
    events = button.poll(now)
    for event in events:
      if not send_button(event.action, event.started):
        cloudlog.warning("asius.button.bluetooth_unavailable")
    offroad_asleep = sleep.update(sm, now, any(event.action == 'press' for event in events))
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
    manual_channels = live_led_channels(sm, live_request, limit)
    led.set_channels(pairing_channels or manual_channels or automatic_led_channels(sm, brightness, now, setup_complete, offroad_asleep))
    rk.keep_time()

  button.close()
  led.set_channels(uniform_channels(OFF, 0), force=True)


if __name__ == "__main__":
  main()
