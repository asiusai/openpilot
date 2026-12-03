"""Asius v0 LEDs, numbered left to right when facing the light windows."""
import math

ORANGE_RGB = (255, 32, 0)
LED_BRIGHTNESS = (1.,) * 8
BOOT_BRIGHTNESS = 5  # Default before camera exposure is available.
MIN_AUTO_BRIGHTNESS = 5  # Approximately 2%.
MAX_AUTO_BRIGHTNESS = 127  # 50%, rounded down to stay within the cap.


def camera_channels(colors: list[list[float]]) -> dict[int, list[float]]:
  # Logical LEDs 1..8 run opposite to the camera board/package numbering.
  scaled = [[channel * scale for channel in color] for color, scale in zip(colors, LED_BRIGHTNESS, strict=True)]
  channels = [channel for color in reversed(scaled) for channel in color]
  return {1: [0] * 12, 2: channels[:12], 3: channels[12:]}


def calibration_channels(percent: float, brightness: int) -> dict[int, list[float]]:
  brightness = max(0, min(MAX_AUTO_BRIGHTNESS, brightness))
  percent = max(0., min(100., percent)) if math.isfinite(percent) else 0.
  colors: list[list[float]] = [[0, 0, 0] for _ in range(8)]
  for step, index in enumerate(range(8)):
    level = max(0., min(1., percent / 12.5 - step))
    # The first orange light identifies calibration even before it progresses.
    if index == 0:
      level = 1.
    # Preserve the orange ratio while an LED fills; integer rounding erased green.
    colors[index] = [channel * level * brightness / 255. for channel in ORANGE_RGB]
  return camera_channels(colors)
