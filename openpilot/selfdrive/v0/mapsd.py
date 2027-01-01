"""Asius v0 mapsd using Protomaps and rendering once per new GNSS fix."""
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.mapsd import MapsD
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import SIZE, MapRenderer
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.tiles import RemoteTiles
from openpilot.system.asius.navigation import resolve_pmtiles_url

RETRY_SECONDS = 10
_ZERO_BYTES = bytes(SIZE * SIZE)


class ProtomapsTiles(RemoteTiles):
  def _fetch(self, offset: int, length: int) -> bytes:
    if time.time() >= self.expires - 60:  # noqa: TID251
      self.url, self.expires = resolve_pmtiles_url(self.session, self.cache)
    return super()._fetch(offset, length)


class V0MapsD(MapsD):
  def __init__(self):
    super().__init__()
    self.route_version = 0
    self.rendered: tuple[tuple[int, int], bytes] | None = None

  def update_bytes(self, sm) -> tuple[bytes, int]:
    if sm.updated["navRoute"]:
      route = np.array([(c.longitude, c.latitude) for c in sm["navRoute"].coordinates], dtype=np.float64).reshape((-1, 2))
      self.route_version = sm.logMonoTime["navRoute"]
      if not np.array_equal(route, self.route):
        self.route = route
        self.tracker = RouteTracker(route) if len(route) >= 2 else None
        self.prefetched = False
        self.rendered = None

    source = latest_gps_source(sm)
    if self.tracker is None or source is None:
      return _ZERO_BYTES, 0

    gps_mono_time = sm.logMonoTime[source]
    key = (gps_mono_time, self.route_version)
    if self.rendered is not None and self.rendered[0] == key:
      return self.rendered[1], gps_mono_time

    now = time.monotonic()
    try:
      if now < self.retry_at:
        return _ZERO_BYTES, 0
      if self.renderer is None:
        self.renderer = MapRenderer(PMTiles(ProtomapsTiles()))
      if not self.prefetched:
        self.renderer.prefetch(self.route)
        self.prefetched = True
      gps = sm[source]
      image, valid = self.renderer.render(*self.tracker.snap(gps.longitude, gps.latitude), self.route)
      if valid:
        data = image.tobytes()
        self.rendered = (key, data)
        return data, gps_mono_time
    except Exception:
      cloudlog.exception("mapsd.render_failed")
      self.close()
      self.retry_at = now + RETRY_SECONDS
    return _ZERO_BYTES, 0

  def update(self, sm) -> tuple[np.ndarray, int]:
    data, timestamp = self.update_bytes(sm)
    return np.frombuffer(data, dtype=np.uint8).reshape((SIZE, SIZE)), timestamp

  def close(self):
    super().close()
    self.rendered = None


def main():
  rk = Ratekeeper(20.0)
  sm = messaging.SubMaster(["gpsLocation", "gpsLocationExternal", "navRoute"])
  server = VisionIpcServer("mapsd")
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_MAP, 4, SIZE, SIZE, SIZE * SIZE, SIZE, SIZE * SIZE)
  server.start_listener()
  mapsd = V0MapsD()
  try:
    while True:
      sm.update(0)
      data, timestamp = mapsd.update_bytes(sm)
      server.send(VisionStreamType.VISION_STREAM_MAP, data, rk.frame, timestamp, time.monotonic_ns())
      rk.keep_time()
  finally:
    mapsd.close()


if __name__ == "__main__":
  main()
