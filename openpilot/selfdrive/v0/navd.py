#!/usr/bin/env python3
"""navd on Asius v0: the stock route engine at 5 Hz with the route store of the app, the Asius map proxy,
route previews, the last known position, and a wrong-way check."""
import os
import signal
import threading
import time

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.navd import MANEUVER_TRANSITION_THRESHOLD, REROUTE_DISTANCE, RouteEngine, set_banner
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance, local_meters, nearest_segment
from openpilot.system.asius.navigation import PreviewStore, RouteStore
from openpilot.system.asius.http_proxy import request_json

NAVIGATION_HZ = 5
# Turned onto the next step: this far along it, this close to it, and closer to it than to the current step
NEXT_STEP_ADVANCE_ALONG = 8.0
NEXT_STEP_ADVANCE_LATERAL = 12.0
NEXT_STEP_ADVANCE_MARGIN = 3.0
NEXT_STEP_NEAR = 25.0  # m before the maneuver where the next step counts as on route
REROUTE_COUNTER_MIN = 3 * NAVIGATION_HZ
ROUTE_RESEND_PERIOD = 10 * NAVIGATION_HZ  # updates; a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10 * NAVIGATION_HZ  # ten seconds between route requests


class AsiusRouteEngine(RouteEngine):
  def __init__(self, sm, pm, params=None, store=None):
    super().__init__(sm, pm, params)
    self.store = store if store is not None else RouteStore(self.params)
    saved_position = self.store.position()
    self.last_position = tuple(saved_position) if saved_position else None  # (longitude, latitude)
    self.last_position_save = 0.
    self.last_known = True
    self.destination_request = None
    self.started = False
    self.last_speed = 0.
    self.did_calculate = False
    self.step_lengths = None  # meters of each step's geometry (Mapbox step['distance'] differs from it)
    self.step_local: list[np.ndarray] | None = None
    self.step_cum: list[np.ndarray] | None = None
    self._params_dir = self.params.get_param_path()
    self._params_mtime: int | None = None
    self._cached_destination = None
    self._step_proj_cache: dict[int, tuple[tuple[float, float], int, np.ndarray, int, float, float]] = {}

  def _project_step(self, step_idx: int) -> tuple[np.ndarray, int, float, float]:
    assert self.route_geometry is not None and self.last_position is not None
    assert self.step_local is not None and self.step_cum is not None
    path = self.route_geometry[step_idx]
    cached = self._step_proj_cache.get(step_idx)
    if cached is not None and cached[0] == self.last_position and cached[1] == id(path):
      return cached[2], cached[3], cached[4], cached[5]
    local = self.step_local[step_idx]
    p = local_meters(self.last_position, path[0])
    if len(path) < 2:
      idx, along, lateral = 0, 0.0, float(np.linalg.norm(p))
    else:
      idx, frac, lateral = nearest_segment(local[:-1], local[1:], p)
      cum = self.step_cum[step_idx]
      along = float(cum[idx] + frac * (cum[idx + 1] - cum[idx]))
      for end, (a, b), sign in ((idx == len(path) - 2 and frac >= 1.0, (local[-2], local[-1]), 1.0),
                                (idx == 0 and frac <= 0.0, (local[0], local[1]), -1.0)):
        norm = float(np.hypot(*(b - a)))
        if end and norm > 1e-6:
          beyond = float(np.dot(p - (b if sign > 0 else a), b - a) / norm)
          if beyond * sign > 0.0:
            along += beyond
    if len(self._step_proj_cache) > 4:
      self._step_proj_cache.clear()
    self._step_proj_cache[step_idx] = (self.last_position, id(path), local, idx, along, lateral)
    return local, idx, along, lateral

  def _read_destination(self):
    try:
      mtime = os.stat(self._params_dir).st_mtime_ns
    except OSError:
      mtime = None
    if mtime is None or mtime != self._params_mtime:
      self._cached_destination = self.params.get("NavDestination") if self.params.get_bool("NavigationEnabled") else None
      self._params_mtime = mtime
    return self._cached_destination

  def set_route(self, steps: list[dict], geometry: list[np.ndarray], step_idx: int) -> None:
    self.route = steps
    self.route_geometry = geometry
    self.step_local = [local_meters(path, path[0]) for path in geometry]
    self.step_cum = [cumulative_distance(path) for path in geometry]
    self.step_lengths = [float(cum[-1]) if len(path) > 1 else float(step['distance'])
                         for step, path, cum in zip(steps, geometry, self.step_cum, strict=True)]
    self.step_idx = step_idx
    self._step_proj_cache.clear()

  def clear_route(self):
    super().clear_route()
    self.step_lengths = None
    self.step_local = None
    self.step_cum = None
    self._step_proj_cache.clear()

  def near_next_step(self, along: float) -> bool:
    """Near the end of the current step and on the next step's road: turning onto it, not off route."""
    assert self.route is not None and self.route_geometry is not None and self.step_lengths is not None and self.step_idx is not None
    if self.step_idx + 1 >= len(self.route) or self.step_lengths[self.step_idx] - along >= NEXT_STEP_NEAR:
      return False
    return self._project_step(self.step_idx + 1)[3] <= REROUTE_DISTANCE

  def update_position(self):
    self.started = bool(self.sm.valid["deviceState"] and self.sm.alive["deviceState"] and self.sm["deviceState"].started)
    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position = (gps.longitude, gps.latitude)
      self.last_speed = getattr(gps, "speed", 0.)
      self.last_bearing = gps.bearingDeg if self.last_speed >= 1 and getattr(gps, "bearingAccuracyDeg", 0.) <= 45 else None
      if time.monotonic() - self.last_position_save >= 5:
        self.last_position_save = time.monotonic()
        try:
          self.store.save_position(self.last_position)
        except OSError:
          cloudlog.exception("navd.failed_to_save_position")
    self.last_known = source is None

  def persist_position(self):
    if self.last_position is not None:
      self.store.save_position(self.last_position, force=True)

  def update(self):
    self.sm.update(0)
    self.update_position()
    route = self.route
    self.did_calculate = False
    try:
      self.recompute_route(gps_ok=not self.last_known)
      if self.did_calculate:
        # HTTP can take seconds. Never publish guidance from the pre-request fix.
        self.sm.update(0)
        self.update_position()
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def recompute_route(self, gps_ok: bool):
    destination = self._read_destination()
    if destination is None:
      self.clear_route()
      self.recompute_hold = 0
      return
    if self.last_position is None:
      self.store.publish(destination, status="waitingForGps")
      return
    new_destination = (destination['longitude'], destination['latitude'])
    changed = destination != self.destination_request

    # Don't recompute when GPS drifts in tunnels
    if not changed and self.step_idx is not None and (not gps_ok or not self.started):
      return

    self.recompute_hold -= 1
    if changed or (self.should_recompute() and self.recompute_hold <= 0):
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.reroute_counter = 0

  def calculate_route(self, destination):
    self.did_calculate = True
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    request = self.params.get("NavDestination")
    changed = isinstance(request, dict) and request.get("requestId") and request != self.destination_request
    selected = PreviewStore(self.params).take_selected(request) if changed else None
    self.destination_request = request
    self.clear_route()
    self.nav_destination = destination
    if selected is not None:
      try:
        self.accept_route(request, selected, resume=True)
      except (ValueError, KeyError, IndexError):
        self.store.publish(request, status="error", error="Invalid selected route. Refresh the routes.")
        self.clear_route()
      return
    self.store.publish(request, status="loading")

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    origin, target = self.last_position, destination
    params = {'from': f'{origin[0]:.6f},{origin[1]:.6f}', 'to': f'{target[0]:.6f},{target[1]:.6f}', 'alternatives': 'false', 'language': lang}
    if self.last_bearing is not None:
      params['bearing'] = str(round(self.last_bearing) % 360)

    try:
      r = request_json('/directions', params, params=self.params, destination=request)
      if self.params.get("NavDestination") != request:
        return
      if len(r['routes']):
        self.accept_route(request, r['routes'][0])
      else:
        self.store.publish(request, status="error", error="No driving route found")
        cloudlog.warning("Got empty route response")
        self.clear_route()
    except (requests.exceptions.RequestException, ValueError, KeyError, IndexError):
      self.store.publish(request, status="error", error="Cannot load route. Connect the device or an app to the internet.")
      cloudlog.exception("failed to get route")
      self.clear_route()

  def accept_route(self, request, route, resume=False):
    steps = route['legs'][0]['steps']
    geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in steps]
    if not steps or any(len(path) < 2 or not np.isfinite(path).all() for path in geometry):
      raise ValueError("Invalid route geometry")
    assert self.last_position is not None
    origin = {'longitude': self.last_position[0], 'latitude': self.last_position[1]}
    if self.store.publish(request, route=route, origin=origin, last_known=self.last_known):
      self.set_route(steps, geometry, min(range(len(geometry)), key=lambda i: along_path(geometry[i], self.last_position)[1]) if resume else 0)

  def send_instruction(self):
    if not self.started or self.last_known or self.step_idx is None:
      self.pm.send('navInstruction', messaging.new_message('navInstruction', valid=False))
      return

    assert self.route is not None and self.route_geometry is not None and self.step_lengths is not None and self.last_position is not None
    msg = messaging.new_message('navInstruction', valid=True)
    step = self.route[self.step_idx]
    step_length = self.step_lengths[self.step_idx]
    _, _, along_geometry, lateral = self._project_step(self.step_idx)
    distance_to_maneuver_along_geometry = step_length - along_geometry

    banners = step.get('bannerInstructions') or []
    if not banners and self.step_idx == len(self.route) - 1:
      banners = self.route[max(self.step_idx - 1, 0)].get('bannerInstructions') or []

    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banners, distance_to_maneuver_along_geometry)

    remaining = max(0., min(1., 1.0 - along_geometry / max(step_length, 1.0)))
    future = self.route[self.step_idx + 1:]
    msg.navInstruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

    turned_onto_next = False
    if self.step_idx + 1 < len(self.route) and distance_to_maneuver_along_geometry < NEXT_STEP_NEAR:
      _, _, along_next, lateral_next = self._project_step(self.step_idx + 1)
      turned_onto_next = (along_next > NEXT_STEP_ADVANCE_ALONG and lateral_next < NEXT_STEP_ADVANCE_LATERAL and
                          lateral_next + NEXT_STEP_ADVANCE_MARGIN < lateral)
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD or turned_onto_next:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.clear_route()

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    path = self.route_geometry[self.step_idx]
    local, index, along, lateral = self._project_step(self.step_idx)
    if self.near_next_step(along):
      self.reroute_counter = 0
      return False

    wrong_way = False
    if self.last_bearing is not None and self.last_speed >= 3 and len(path) > 1:
      direction = local[index + 1] - local[index]
      heading = np.degrees(np.arctan2(direction[0], direction[1]))
      wrong_way = abs((self.last_bearing - heading + 180) % 360 - 180) > 100
    if wrong_way or lateral > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'deviceState'])

  rk = Ratekeeper(NAVIGATION_HZ, print_delay_threshold=None)
  route_engine = AsiusRouteEngine(sm, pm)
  stop = threading.Event()
  signal.signal(signal.SIGTERM, lambda *_: stop.set())
  signal.signal(signal.SIGINT, lambda *_: stop.set())
  try:
    while not stop.is_set():
      route_engine.update()
      if not route_engine.started and route_engine.route is None and route_engine.destination_request is None:
        stop.wait(0.8)
      else:
        rk.keep_time()
  finally:
    route_engine.persist_position()


if __name__ == "__main__":
  main()
