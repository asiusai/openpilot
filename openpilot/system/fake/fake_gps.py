#!/usr/bin/env python3
"""Fake m10d: publishes gpsLocationExternal at 10 Hz.

In mode="track" (default), replays /data/fake-media/gps.json frame-locked to
narrowRoadCameraState.frameId (20 fps, looping every 60 s) when onroad, and holds
its position when parked. In mode="fixed", publishes configured lat/lon with
optional auto_move integration along bearing.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import signal
import time
from pathlib import Path

from openpilot.cereal import log, messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.system.fake.state import VIDEO_SYNC_FILE, StateWatcher

EARTH_RADIUS_M = 6_371_000.0
MEDIA_DIR = Path(os.environ.get("ASIUS_FAKE_MEDIA_DIR", "/data/fake-media"))
TRACK_FILE = MEDIA_DIR / "gps.json"
DEFAULT_DURATION_S = 60.0
CAM_FPS = 20.0

# Track entry: [t_sec, lat, lon, speed_ms, bearing_deg, accuracy_m]
Fix = tuple[float, float, float, float, float, float]


def read_video_sync() -> int:
  try:
    return int(VIDEO_SYNC_FILE.read_text(encoding="utf-8").strip())
  except (OSError, ValueError):
    return 0


def load_track() -> tuple[list[float], list[Fix], float]:
  try:
    raw = json.loads(TRACK_FILE.read_text(encoding="utf-8"))
    fixes: list[Fix] = [(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in raw if len(r) >= 6]
    if not fixes:
      return [], [], DEFAULT_DURATION_S
    times = [f[0] for f in fixes]
    duration = max(DEFAULT_DURATION_S, times[-1] + 0.2)
    return times, fixes, duration
  except (OSError, ValueError, TypeError):
    return [], [], DEFAULT_DURATION_S


def lerp_angle(a: float, b: float, alpha: float) -> float:
  diff = ((b - a + 180.0) % 360.0) - 180.0
  return (a + diff * alpha) % 360.0


def sample_track(times: list[float], fixes: list[Fix], t: float) -> tuple[float, float, float, float, float]:
  idx = bisect.bisect_right(times, t)
  if idx <= 0:
    _, lat, lon, spd, brg, acc = fixes[0]
    return lat, lon, spd, brg, acc
  if idx >= len(fixes):
    _, lat, lon, spd, brg, acc = fixes[-1]
    return lat, lon, spd, brg, acc
  t0, lat0, lon0, spd0, brg0, acc0 = fixes[idx - 1]
  t1, lat1, lon1, spd1, brg1, acc1 = fixes[idx]
  span = t1 - t0
  alpha = (t - t0) / span if span > 1e-6 else 0.0
  return (
    lat0 + (lat1 - lat0) * alpha,
    lon0 + (lon1 - lon0) * alpha,
    spd0 + (spd1 - spd0) * alpha,
    lerp_angle(brg0, brg1, alpha),
    acc0 + (acc1 - acc0) * alpha,
  )


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  pm = messaging.PubMaster(["gpsLocationExternal"])
  sm = messaging.SubMaster(["narrowRoadCameraState"])
  watcher = StateWatcher()
  rk = Ratekeeper(10, print_delay_threshold=None)

  times, fixes, duration = load_track()
  last_seed: tuple[float, float] | None = None
  lat = 58.3641446
  lon = 26.7405041
  track_t = 0.0
  last_t = time.monotonic()

  while not done:
    now = time.monotonic()
    dt = max(0.0, min(1.0, now - last_t))
    last_t = now
    sm.update(0)
    st = watcher.get(now)
    g = st["gps"]
    c = st["car"]
    p = st["panda"]
    onroad = bool(p["connected"] and (p["ignition_line"] or p["ignition_can"]))

    mode = g.get("mode", "track")
    if mode == "track" and fixes:
      last_seed = None
      if onroad:
        if sm.seen["narrowRoadCameraState"] and sm.alive["narrowRoadCameraState"]:
          offset = read_video_sync()
          track_t = (max(0, sm["narrowRoadCameraState"].frameId - offset) / CAM_FPS) % duration
        else:
          track_t = (track_t + dt) % duration
      lat, lon, speed_ms, bearing, accuracy = sample_track(times, fixes, track_t)
      if not onroad:
        speed_ms = 0.0
      if g.get("speed_kph") is not None:
        speed_ms = max(0.0, float(g["speed_kph"]) / 3.6)
    else:
      seed = (float(g["lat"]), float(g["lon"]))
      if seed != last_seed:
        last_seed = seed
        lat, lon = seed
      speed_kph = float(c["speed_kph"]) if g.get("speed_kph") is None else float(g["speed_kph"])
      speed_ms = max(0.0, speed_kph / 3.6)
      bearing = float(g["bearing"]) % 360.0
      accuracy = float(g.get("accuracy", 1.8))
      if g.get("auto_move") and g.get("has_fix") and speed_ms > 0.0:
        dist = speed_ms * dt
        rad = math.radians(bearing)
        lat += math.degrees((dist * math.cos(rad)) / EARTH_RADIUS_M)
        cos_lat = max(0.01, math.cos(math.radians(lat)))
        lon += math.degrees((dist * math.sin(rad)) / (EARTH_RADIUS_M * cos_lat))

    if g.get("connected", True):
      has_fix = bool(g.get("has_fix", True))
      msg = messaging.new_message("gpsLocationExternal", valid=has_fix)
      loc = msg.gpsLocationExternal
      loc.source = log.GpsLocationData.SensorSource.ublox
      loc.hasFix = has_fix
      loc.latitude = lat if has_fix else 0.0
      loc.longitude = lon if has_fix else 0.0
      loc.altitude = float(g.get("alt", 45.0)) if has_fix else 0.0
      loc.speed = speed_ms if has_fix else 0.0
      loc.bearingDeg = bearing if has_fix else 0.0
      loc.bearingAccuracyDeg = 2.0 if has_fix else 180.0
      loc.horizontalAccuracy = accuracy if has_fix else 999.0
      loc.verticalAccuracy = 3.0 if has_fix else 999.0
      loc.speedAccuracy = 0.2 if has_fix else 99.0
      loc.unixTimestampMillis = int(time.time() * 1000)  # noqa: TID251
      pm.send("gpsLocationExternal", msg)

    rk.keep_time()


if __name__ == "__main__":
  main()
