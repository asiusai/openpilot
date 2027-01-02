#!/usr/bin/env python3
"""Fake ledd: runs real v0 LED logic and records every state transition to JSON/JSONL."""
from __future__ import annotations

import signal
import time

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.selfdrive.v0 import ledd
from openpilot.system.asius.onboarding import onboarding_status
from openpilot.system.fake.state import LED_LOG_FILE, LED_STATE_FILE, append_event, wall_time, write_snapshot


def describe_colors(colors: list[list[float]] | None) -> str:
  if not colors:
    return "off"
  rounded = [(round(c[0]), round(c[1]), round(c[2])) for c in colors]
  if all(c == (0, 0, 0) for c in rounded):
    return "off"
  unique = set(rounded)
  if len(unique) == 1:
    r, g, b = rounded[0]
    if r > 0 and g == 0 and b == 0:
      return "red"
    if g > 0 and r == 0 and b == 0:
      return "green"
    if b > 0 and r == 0 and g == 0:
      return "blue"
    if r > 0 and b > 0 and g == 0:
      return "purple(setup_pending)"
    if g > 0 and b > 0 and r == 0:
      return "cyan(calibrating)"
    if r > 0 and g > 0 and b == 0:
      return "yellow" if g > r // 2 else "orange"
    return f"rgb({r},{g},{b})"
  lit = sum(1 for c in rounded if any(v > 0 for v in c))
  return f"pattern({lit}/8 lit)"


class FakeAgentLeds(ledd.AgentLeds):
  def __init__(self) -> None:
    super().__init__()
    self.lightd = ledd.LightdClient()
    self.last_logged: list[list[int]] | None = None
    self.last_label: str | None = None
    write_snapshot(LED_STATE_FILE, {"t": round(wall_time(), 3), "label": "boot_trigger", "colors": None})

  def close(self) -> None:
    self.lightd.close()
    super().close()

  def set_colors(self, colors: list[list[float]] | None, force: bool = False) -> None:
    # Forward to lightd if available, ignoring missing hardware/socket.
    try:
      self.lightd.set_colors(colors, force=force)
    except Exception:
      pass
    norm = [[round(c[0]), round(c[1]), round(c[2])] for c in colors] if colors else None
    label = describe_colors(colors)
    if force or label != self.last_label or (norm != self.last_logged and label.startswith("pattern")):
      self.last_logged = norm
      self.last_label = label
      entry = {"t": round(wall_time(), 3), "label": label, "colors": norm}
      write_snapshot(LED_STATE_FILE, entry)
      append_event(LED_LOG_FILE, {"label": label, "colors": norm})


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  params = Params()
  leds = FakeAgentLeds()
  sm = messaging.SubMaster([
    "carControl",
    "carState",
    "controlsState",
    "vehicleParameters",
    "carOutput",
    "deviceState",
    "extrinsicsCalibration",
    "managerState",
    "onroadEvents",
    "pandaStates",
    "selfdriveState",
    "wideRoadCameraState",
  ], ignore_avg_freq=["managerState"])
  rk = Ratekeeper(ledd.RUNTIME_HZ, print_delay_threshold=None)
  setup_complete = True
  next_state_read = 0.0
  steer = ledd.SteerIndicator()
  sleep = ledd.OffroadLedSleep()
  taken_over = False

  while not done:
    sm.update(0)
    now = time.monotonic()
    offroad_asleep = sleep.update(sm, now, leds.button_pressed(now))
    if now >= next_state_read:
      setup_complete = onboarding_status(params)["complete"]
      steer.max_lat_accel = ledd.car_max_lat_accel(params, steer.max_lat_accel)
      next_state_read = time.monotonic() + 0.2
    if not taken_over:
      taken_over = ledd.take_over_leds(sm, now)
      if not taken_over:
        rk.keep_time()
        continue
    brightness = ledd.camera_led_brightness(sm)
    leds.set_colors(ledd.automatic_led_channels(sm, brightness, now, setup_complete, offroad_asleep, steer))
    rk.keep_time()

  leds.set_colors(None, force=True)
  leds.close()


if __name__ == "__main__":
  main()
