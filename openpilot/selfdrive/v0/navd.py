#!/usr/bin/env python3
"""navd on Asius v0: the stock route engine at 5 Hz with the route store of the app, the Asius map proxy,
route previews, the last known position, and a wrong-way check."""
import time

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.navd import REROUTE_DISTANCE, RouteEngine
from openpilot.selfdrive.navigation.route import along_path, local_meters, nearest_segment
from openpilot.system.asius.navigation import PreviewStore, RouteStore
from openpilot.system.asius.http_proxy import request_json

NAVIGATION_HZ = 5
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

  def update_position(self):
    self.started = bool(self.sm.valid["deviceState"] and self.sm.alive["deviceState"] and self.sm["deviceState"].started)
    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position = (gps.longitude, gps.latitude)
      self.last_speed = getattr(gps, "speed", 0.)
      self.last_accuracy = float(getattr(gps, "horizontalAccuracy", 0.0) or 0.0)
      self.last_bearing = gps.bearingDeg if self.last_speed >= 1 and getattr(gps, "bearingAccuracyDeg", 0.) <= 45 else None
      if time.monotonic() - self.last_position_save >= 5:
        self.last_position_save = time.monotonic()
        try:
          self.store.save_position(self.last_position)
        except OSError:
          cloudlog.exception("navd.failed_to_save_position")
    self.last_known = source is None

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
    destination = self.params.get("NavDestination") if self.params.get_bool("NavigationEnabled") else None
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
      step_idx = min(range(len(geometry)), key=lambda i: along_path(geometry[i], self.last_position)[1]) if resume else 0
      self._set_route_data(route, steps, geometry, step_idx=step_idx)

  def send_instruction(self):
    if not self.started or self.last_known:
      self.pm.send('navInstruction', messaging.new_message('navInstruction', valid=False))
      return
    super().send_instruction()

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.step_lengths is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    path = self.route_geometry[self.step_idx]
    along_cur, lat_cur = along_path(path, self.last_position)
    # Don't trigger a spurious reroute while turning onto the next step
    if self.step_idx + 1 < len(self.route) and (self.step_lengths[self.step_idx] - along_cur) < 25.0:
      if along_path(self.route_geometry[self.step_idx + 1], self.last_position)[1] <= REROUTE_DISTANCE:
        self.reroute_counter = 0
        return False

    wrong_way = False
    if self.last_bearing is not None and self.last_speed >= 3 and len(path) > 1:
      local = local_meters(path, self.last_position)
      index, _, _ = nearest_segment(local[:-1], local[1:], np.zeros(2))
      direction = local[index + 1] - local[index]
      heading = np.degrees(np.arctan2(direction[0], direction[1]))
      wrong_way = abs((self.last_bearing - heading + 180) % 360 - 180) > 100
    if wrong_way or lat_cur > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'deviceState'])

  rk = Ratekeeper(NAVIGATION_HZ)
  route_engine = AsiusRouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
