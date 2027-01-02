import json
import math
import os
import select
import signal
import socket
import time
from dataclasses import dataclass

from openpilot.cereal import log, opendbc_import_path
from openpilot.system.asius.vamos import AGENT_SOCKET, PROTOCOL as AGENT_PROTOCOL

LED_SYSFS_ROOT = "/sys/class/leds"
LED_OVERRIDE_MARKER = "/run/vamos/vamosd/led-override"
# Logical LEDs 1..8 -> (camera board 2 or 3, package 0..3)
LED_SLOTS = (
  (3, 3), (3, 2), (3, 1), (3, 0),
  (2, 3), (2, 2), (2, 1), (2, 0),
)

STARTUP_GRACE = 30.
OFFROAD_SLEEP_TIMEOUT = 30.
RUNTIME_HZ = 20.
STARTED_AT = time.monotonic()
AGENT_RECONNECT_SECONDS = 2.
AGENT_MAX_LINE_BYTES = 16 * 1024
ORANGE_RGB = (255, 32, 0)
CYAN_RGB = (0, 180, 180)  # Calibration: distinct from the orange attention warning.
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
SYSTEM_FAULT_EVENT_IDS = frozenset(getattr(log.OnroadEvent.EventName, name) for name in SYSTEM_FAULT_EVENTS)
INITIALIZING_EVENT_ID = log.OnroadEvent.EventName.selfdriveInitializing
# Steering indicator, like the mici torque bar: while engaged, the lit LEDs shrink toward the turn side as the
# steering use grows, and the color moves from green to yellow to red. The steering limit alert is always red.
STEER_FILTER_TAU = 0.1        # s, same as the mici torque bar
STEER_FULL_WIDTH = 0.15       # steering use below this keeps all eight LEDs lit
STEER_YELLOW = (0.5, 0.75)    # steering use where green fades to yellow ...
STEER_RED = (0.75, 1.0)       # ... and yellow fades to red
STEER_MIN_WIDTH = 2.          # two LEDs at the end at full steering use
DEFAULT_MAX_LAT_ACCEL = 3.0   # m/s^2, without CarParams
YELLOW_RGB = (255, 190, 0)
# Alerts the LEDs show in their own way: the steering limit in the steering indicator, the lane change chime not at all
LED_OWN_ALERTS = ('steerSaturated',)
WARNING_ALERT_SOUNDS = {"warningSoft", "warningImmediateSystem", "warningImmediateUser", "prompt", "promptRepeat",
                        "promptDistracted", "preAlert"}

@dataclass(frozen=True)
class LedState:
  name: str
  red: int
  green: int
  blue: int


GREEN = LedState("green", 0, 180, 0)
SETUP_PENDING = LedState("setup_pending", 180, 0, 180)
BLUE = LedState("blue", 0, 0, 180)
CALIBRATING = LedState("calibrating", *CYAN_RGB)
RED = LedState("red", 180, 0, 0)
DM_WARNING = LedState("dm_warning", *ORANGE_RGB)
OFF = LedState("off", 0, 0, 0)


def clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


def interp(value: float, x0: float, x1: float, y0: float, y1: float) -> float:
  return y0 + (clamp((value - x0) / (x1 - x0), 0., 1.) * (y1 - y0))


def fresh(sm, service: str) -> bool:
  return sm.seen[service] and sm.alive[service] and sm.valid[service]


# LEDs 1-8 run left to right facing the light windows, opposite to the board/package numbering.
# From the driver's seat, LED 1 is on the right and LED 8 on the left.
def uniform_channels(state: LedState, brightness: int) -> list[list[float]]:
  # All LEDs in one color, the brightest channel at brightness (at most MAX_AUTO_BRIGHTNESS).
  peak = max(state.red, state.green, state.blue)
  scale = int(clamp(brightness, 0, MAX_AUTO_BRIGHTNESS)) / peak if peak > 0 else 0.
  return [[round(state.red * scale), round(state.green * scale), round(state.blue * scale)]] * 8


def calibration_channels(percent: float, brightness: int) -> list[list[float]]:
  brightness = max(0, min(MAX_AUTO_BRIGHTNESS, brightness))
  percent = clamp(percent, 0., 100.) if math.isfinite(percent) else 0.
  # LED 1 always shows calibration; float levels keep the color ratio exact at low brightness.
  levels = [1.] + [clamp(percent / 12.5 - i, 0., 1.) for i in range(1, 8)]
  return [[channel * level * brightness / 255. for channel in CYAN_RGB] for level in levels]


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


_panda_summary: dict = {"key": None, "count": 0, "any_unknown": False, "any_fault": False, "all_ignition_off": False}


def _panda_flags(sm) -> tuple[int, bool, bool, bool]:
  states = sm['pandaStates']
  key = (id(states), sm.logMonoTime['pandaStates'])
  if _panda_summary["key"] != key:
    count = len(states)
    any_unknown = False
    any_fault = False
    all_ignition_off = count > 0
    for p in states:
      is_unknown = p.pandaType == log.PandaState.PandaType.unknown
      if is_unknown:
        any_unknown = True
        all_ignition_off = False
      elif p.ignitionLine or p.ignitionCan:
        all_ignition_off = False
      if not any_fault and (p.faultStatus == log.PandaState.FaultStatus.faultPerm or p.heartbeatLost or any(panda_fault(f) for f in p.faults)):
        any_fault = True
    _panda_summary["key"] = key
    _panda_summary["count"] = count
    _panda_summary["any_unknown"] = any_unknown
    _panda_summary["any_fault"] = any_fault
    _panda_summary["all_ignition_off"] = all_ignition_off
  return _panda_summary["count"], _panda_summary["any_unknown"], _panda_summary["any_fault"], _panda_summary["all_ignition_off"]


def panda_disconnected(sm) -> bool:
  if sm.seen['managerState'] and not manager_processes(sm).get("pandad", (True, False))[0]:
    return False
  if not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return True
  count, any_unknown, _, _ = _panda_flags(sm)
  return count == 0 or any_unknown


def panda_fault(fault) -> bool:
  # A busy car bus trips the interrupt-rate checks. The Panda keeps working, so they are not faults.
  return not str(fault).startswith('interruptRate')


def panda_failed(sm) -> bool:
  if panda_disconnected(sm):
    return True
  if not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return False
  return _panda_flags(sm)[2]


def awaiting_first_selfdrive_state(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  first_message_pending = not sm.seen['selfdriveState'] or getattr(sm, 'recv_time', {}).get('selfdriveState', 0.) < started_at
  return started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and first_message_pending


def _event_id(event) -> int | str:
  name = event.name
  return getattr(name, 'raw', name)


def driving_initializing(sm) -> bool:
  started_at = getattr(sm['deviceState'], 'startedMonoTime', 0) / 1e9
  initializing_event = fresh(sm, 'onroadEvents') and any(
    _event_id(event) == INITIALIZING_EVENT_ID or str(event.name) == 'selfdriveInitializing' for event in sm['onroadEvents']
  )
  return started_at > 0 and 0 <= time.monotonic() - started_at < STARTUP_GRACE and (awaiting_first_selfdrive_state(sm) or initializing_event)


def persistent_error(sm) -> bool:
  if (sm.seen['deviceState'] and sm.alive['deviceState'] and sm['deviceState'].started and
      not fresh(sm, 'selfdriveState') and not awaiting_first_selfdrive_state(sm)):
    return True
  if fresh(sm, 'deviceState'):
    if sm['deviceState'].thermalStatus >= log.DeviceState.ThermalStatus.overheated:
      return True
    if sm['deviceState'].started and fresh(sm, 'onroadEvents'):
      for event in sm['onroadEvents']:
        eid = _event_id(event)
        if eid in SYSTEM_FAULT_EVENT_IDS or (isinstance(eid, str) and eid in SYSTEM_FAULT_EVENTS):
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
  if selfdrive_state.alertType.startswith(LED_OWN_ALERTS):
    return None
  return RED if str(selfdrive_state.alertSound) in WARNING_ALERT_SOUNDS else None


def calibration_state(sm) -> LedState | None:
  if not fresh(sm, 'extrinsicsCalibration') or not fresh(sm, 'deviceState') or not sm['deviceState'].started:
    return None
  if sm['extrinsicsCalibration'].calStatus == log.ExtrinsicsCalibration.Status.invalid:
    return RED
  if sm['extrinsicsCalibration'].calStatus != log.ExtrinsicsCalibration.Status.calibrated:
    return CALIBRATING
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


class OffroadLedSleep:
  def __init__(self) -> None:
    self.offroad_since: float | None = None

  def update(self, sm, now: float, button_pressed: bool) -> bool:
    # Require fresh ignition data, including when openpilot cannot start.
    ignition_off = fresh(sm, 'pandaStates') and _panda_flags(sm)[3]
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


class SteerIndicator:
  """Steering use from -1 (full right) to 1 (full left), estimated and filtered like the mici torque bar."""

  def __init__(self, dt: float = 1. / RUNTIME_HZ) -> None:
    from openpilot.common.filter_simple import FirstOrderFilter
    self.filter = FirstOrderFilter(0., STEER_FILTER_TAU, dt)
    self.max_lat_accel = DEFAULT_MAX_LAT_ACCEL

  def update(self, sm) -> float:
    use = 0.
    if all(fresh(sm, s) for s in ('controlsState', 'carState', 'carControl')) and sm['carControl'].latActive:
      controls_state, v_ego = sm['controlsState'], sm['carState'].vEgo
      if controls_state.lateralControlState.which() in ('angleState', 'curvatureState'):
        actual = controls_state.curvature * v_ego ** 2
        desired = controls_state.desiredCurvature * v_ego ** 2
        # Road roll is less accurate near standstill
        roll = sm['vehicleParameters'].roll * 9.81 * interp(v_ego, 5., 15., 0., 1.) if fresh(sm, 'vehicleParameters') else 0.
        use = (actual - roll + desired - actual) / max(self.max_lat_accel, 0.1)
      elif fresh(sm, 'carOutput'):
        use = sm['carOutput'].actuatorsOutput.torque
    use = clamp(use, -1., 1.) if math.isfinite(use) else 0.
    return self.filter.update(use)


def steer_saturated(sm) -> bool:
  return fresh(sm, 'selfdriveState') and sm['selfdriveState'].alertType.startswith('steerSaturated')


def steer_channels(use: float, saturated: bool, brightness: int) -> list[list[float]]:
  """Positive use is a left turn: the lit LEDs shrink toward LED 8, the driver's left."""
  amount = clamp(abs(use), 0., 1.)
  width = interp(amount, STEER_FULL_WIDTH, 1., 8., STEER_MIN_WIDTH)
  green, red = (GREEN.red, GREEN.green, GREEN.blue), (RED.red, RED.green, RED.blue)
  if saturated:
    rgb = red
  elif amount < STEER_RED[0]:
    mix = interp(amount, *STEER_YELLOW, 0., 1.)
    rgb = tuple(a + (b - a) * mix for a, b in zip(green, YELLOW_RGB, strict=True))
  else:
    mix = interp(amount, *STEER_RED, 0., 1.)
    rgb = tuple(a + (b - a) * mix for a, b in zip(YELLOW_RGB, red, strict=True))
  peak = max(rgb)
  scale = clamp(brightness, 0, MAX_AUTO_BRIGHTNESS) / peak if peak > 0 else 0.
  levels = [clamp(width - i, 0., 1.) for i in range(8)]
  if use > 0:
    levels.reverse()
  return [[channel * scale * level for channel in rgb] for level in levels]


def automatic_led_channels(sm, brightness: int, now: float, setup_complete: bool, offroad_asleep: bool,
                           steer: SteerIndicator | None = None) -> list[list[float]]:
  state = led_state(sm, now, setup_complete, offroad_asleep)
  if state == CALIBRATING:
    return calibration_channels(sm['extrinsicsCalibration'].calPerc, brightness)
  use = steer.update(sm) if steer is not None else 0.
  if state == GREEN:
    return steer_channels(use, steer_saturated(sm), brightness)
  return uniform_channels(state, brightness)


def openpilot_ready(sm) -> bool:
  """Fresh device and Panda states; onroad also the first selfdrive state after initialization."""
  if not fresh(sm, 'deviceState') or not sm.seen['pandaStates'] or not sm.alive['pandaStates']:
    return False
  return not sm['deviceState'].started or (fresh(sm, 'selfdriveState') and not driving_initializing(sm))


def take_over_leds(sm, now: float) -> bool:
  """Openpilot takes the LEDs from the OS boot comet once, and keeps them.

  Faults take over at once. After the startup grace openpilot takes over in all cases, so a missing Panda shows red.
  VamOS shows pairing over the openpilot colors.
  """
  return openpilot_ready(sm) or persistent_error(sm) or now - STARTED_AT >= STARTUP_GRACE


class SysfsLeds:
  """Direct Linux multicolor LED sysfs controller (kernel enforces thermal RGB derating)."""

  def __init__(self, root: str = LED_SYSFS_ROOT, override_marker: str = LED_OVERRIDE_MARKER) -> None:
    self.root = root
    self.override_marker = override_marker
    self.fds: list[int | None] = [None] * 8
    self.last: list[tuple[int, int, int] | None] = [None] * 8
    self.initialized = False

  def _dir(self, idx: int) -> str:
    cam, pkg = LED_SLOTS[idx]
    return os.path.join(self.root, f"asius:cam{cam}:rgb:{pkg}")

  def close(self) -> None:
    for i, fd in enumerate(self.fds):
      if fd is not None:
        try:
          os.close(fd)
        except OSError:
          pass
        self.fds[i] = None
    self.initialized = False
    self.last = [None] * 8

  def _ensure_init(self) -> bool:
    if self.initialized:
      return True
    for i in range(8):
      d = self._dir(i)
      mi = os.path.join(d, "multi_intensity")
      if not os.path.exists(mi):
        continue
      try:
        with open(os.path.join(d, "trigger"), "w") as f:
          f.write("none")
        with open(os.path.join(d, "brightness"), "w") as f:
          f.write("65535")
        self.fds[i] = os.open(mi, os.O_WRONLY)
      except OSError:
        self.close()
        return False
    self.initialized = any(fd is not None for fd in self.fds)
    self.last = [None] * 8
    return self.initialized

  def restore_comet(self) -> None:
    self.close()
    if os.path.exists(self.override_marker):
      return
    for i in range(8):
      trig = os.path.join(self._dir(i), "trigger")
      if os.path.exists(trig):
        try:
          with open(trig, "w") as f:
            f.write(f"asius-boot-{i + 1}")
        except OSError:
          pass

  def set_colors(self, colors: list[list[float]] | None, force: bool = False) -> None:
    if colors is None:
      self.restore_comet()
      return
    if os.path.exists(self.override_marker):
      # Yield to vamosd pairing/confirm/setup LED override.
      if self.initialized:
        self.close()
      return
    if not self._ensure_init():
      return
    for i, rgb in enumerate(colors):
      fd = self.fds[i]
      if fd is None:
        continue
      scaled = (
        max(1, min(65535, round(rgb[0] * 65535.0 / 255.0))) if rgb[0] > 0.0 else 0,
        max(1, min(65535, round(rgb[1] * 65535.0 / 255.0))) if rgb[1] > 0.0 else 0,
        max(1, min(65535, round(rgb[2] * 65535.0 / 255.0))) if rgb[2] > 0.0 else 0,
      )
      if not force and self.last[i] == scaled:
        continue
      try:
        payload = f"{scaled[0]} {scaled[1]} {scaled[2]}\n".encode()
        os.pwrite(fd, payload, 0)
        self.last[i] = scaled
      except OSError:
        self.close()
        return


class AgentLeds:
  """Subscribes to physical button presses over the VamOS vamosd program socket."""

  def __init__(self, path: str = AGENT_SOCKET) -> None:
    self.path = path
    self.sock: socket.socket | None = None
    self.buffer = b""
    self.next_connect = 0.

  def connect(self, now: float) -> bool:
    if self.sock is not None:
      return True
    if now < self.next_connect:
      return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      sock.connect(self.path)
      sock.setblocking(False)
      self.sock, self.buffer = sock, b""
      self._send({"type": "hello", "protocol": AGENT_PROTOCOL, "name": "openpilot", "methods": []})
      self._send({"type": "subscribe", "events": ["button"]})
      return True
    except OSError:
      sock.close()
      self.next_connect = now + AGENT_RECONNECT_SECONDS
      return False

  def close(self) -> None:
    if self.sock is not None:
      self.sock.close()
      self.sock = None

  def _send(self, message: dict) -> None:
    if self.sock is None:
      return
    try:
      self.sock.settimeout(1.0)
      self.sock.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")
      self.sock.setblocking(False)
    except OSError:
      self.close()

  def button_pressed(self, now: float) -> bool:
    if not self.connect(now):
      return False
    assert self.sock is not None
    pressed = False
    try:
      while True:
        chunk = self.sock.recv(4096)
        if not chunk:
          self.close()
          break
        self.buffer += chunk
        while b"\n" in self.buffer:
          line, self.buffer = self.buffer.split(b"\n", 1)
          if len(line) > AGENT_MAX_LINE_BYTES:
            self.close()
            return pressed
          try:
            message = json.loads(line)
          except ValueError:
            continue
          if isinstance(message, dict):
            pressed |= message.get("type") == "button" and message.get("action") == "press"
        if len(self.buffer) > AGENT_MAX_LINE_BYTES:
          self.close()
          return pressed
    except BlockingIOError:
      pass
    except OSError:
      self.close()
    return pressed


_car_params: dict = {"raw": None, "value": DEFAULT_MAX_LAT_ACCEL}
_car_capnp = None


def car_max_lat_accel(params, current: float) -> float:
  """maxLateralAccel of the current CarParams (card writes them at each start), parsed only when they change."""
  global _car_capnp
  raw = params.get("CarParams")
  if raw and raw != _car_params["raw"]:
    try:
      if _car_capnp is None:
        import fastcapnp as capnp
        # Load car.capnp directly without importing opendbc.car (which pulls in numpy).
        _car_capnp = capnp.load(os.path.join(opendbc_import_path, "car.capnp"), imports=[opendbc_import_path])
      with _car_capnp.CarParams.from_bytes(raw) as cp:
        value = float(cp.maxLateralAccel)
      _car_params["value"] = value if math.isfinite(value) and value > 0 else DEFAULT_MAX_LAT_ACCEL
    except Exception:
      _car_params["value"] = DEFAULT_MAX_LAT_ACCEL
    _car_params["raw"] = raw
  return _car_params["value"] if raw else current


def main() -> None:
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.common.realtime import Ratekeeper
  from openpilot.system.asius.onboarding import onboarding_status

  done = False

  def sigterm_handler(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, sigterm_handler)
  signal.signal(signal.SIGTERM, sigterm_handler)

  params = Params()
  agent = AgentLeds()
  leds = SysfsLeds()
  sm = messaging.SubMaster([
    'carControl',
    'carState',
    'controlsState',
    'vehicleParameters',
    'carOutput',
    'deviceState',
    'extrinsicsCalibration',
    'managerState',
    'onroadEvents',
    'pandaStates',
    'selfdriveState',
    'wideRoadCameraState',
  ], ignore_avg_freq=['managerState'])
  rk = Ratekeeper(RUNTIME_HZ)
  # Settings change rarely; read them only when the params dir mtime changes.
  setup_complete = True
  next_state_read = 0.
  last_params_mtime: int | None = None
  params_dir = params.get_param_path()
  steer = SteerIndicator()
  sleep = OffroadLedSleep()
  taken_over = False
  was_asleep = False

  while not done:
    sm.update(0)
    now = time.monotonic()
    offroad_asleep = sleep.update(sm, now, agent.button_pressed(now))
    if now >= next_state_read:
      try:
        mtime = os.stat(params_dir).st_mtime_ns
      except OSError:
        mtime = None
      if mtime is None or mtime != last_params_mtime:
        setup_complete = onboarding_status(params)["complete"]
        steer.max_lat_accel = car_max_lat_accel(params, steer.max_lat_accel)
        last_params_mtime = mtime
      next_state_read = now + (2.0 if offroad_asleep and setup_complete else 0.2)
    if not taken_over:
      taken_over = take_over_leds(sm, now)
      if not taken_over:
        # The kernel trigger animates the LEDs until openpilot takes over.
        rk.keep_time()
        continue
    # Kernel leds-aw21024 enforces RGB thermal derating directly.
    brightness = camera_led_brightness(sm)
    channels = automatic_led_channels(sm, brightness, now, setup_complete, offroad_asleep, steer)
    leds.set_colors(channels)
    if offroad_asleep and channels == [[0, 0, 0]] * 8 and (not fresh(sm, 'deviceState') or not sm['deviceState'].started):
      if agent.sock is not None:
        try:
          select.select([agent.sock], [], [], 0.45)
        except OSError:
          time.sleep(0.45)
      else:
        time.sleep(0.45)
      was_asleep = True
    else:
      if was_asleep:
        rk = Ratekeeper(RUNTIME_HZ)
        was_asleep = False
      rk.keep_time()

  leds.set_colors(None, force=True)
  leds.close()
  agent.close()


if __name__ == "__main__":
  main()
