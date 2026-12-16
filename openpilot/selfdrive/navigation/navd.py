#!/usr/bin/env python3
import os

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import along_path, angle_diff_deg, chord_bearing, cumulative_distance, local_meters, nearest_segment

REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
NEXT_STEP_ADVANCE_ALONG = 8.0
NEXT_STEP_ADVANCE_LATERAL = 12.0
NEXT_STEP_ADVANCE_MARGIN = 3.0
REROUTE_COUNTER_MIN = 3
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10  # updates (seconds) between route requests
INTERVENING_MIN_AHEAD = 4.0  # m past ego to still count as ahead
INTERVENING_TARGET_MARGIN = 12.0  # m before target maneuver node
LANE_LOOKAHEAD_M = 300.0
SECOND_MANEUVER_LOOKAHEAD_M = 240.0
MAX_UPCOMING_MANEUVERS = 5

LANE_DIRECTION_MAP = {
  'left': 'left',
  'sharp left': 'left',
  'right': 'right',
  'sharp right': 'right',
  'straight': 'straight',
  'slight left': 'slightLeft',
  'slight right': 'slightRight',
}


def set_banner(instruction, banners, distance_to_maneuver):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return
  banner = next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']


def compute_maneuver_geometry(step_geom: np.ndarray, next_geom: np.ndarray | None,
                              next_step: dict | None, m_type: str, m_mod: str) -> tuple[float, float, int]:
  """Return (signed_turn_angle_deg, recommended_entry_speed_ms, roundabout_exit) from route geometry and maneuver."""
  man = (next_step or {}).get('maneuver') or {}
  exit_num = int(man.get('exit') or 0)
  b1 = chord_bearing(step_geom, from_end=True, window_m=22.0)
  b2 = chord_bearing(next_geom, from_end=False, window_m=22.0) if next_geom is not None else None
  if b1 is not None and b2 is not None:
    angle = angle_diff_deg(b1, b2)
  elif 'bearing_before' in man and 'bearing_after' in man:
    angle = angle_diff_deg(float(man['bearing_before']), float(man['bearing_after']))
  else:
    angle = 0.0

  abs_a = abs(angle)
  mt = (m_type or man.get('type') or '').lower()
  mm = (m_mod or man.get('modifier') or '').lower()
  v_target = 0.0

  if mt in ('roundabout', 'rotary', 'roundabout turn'):
    v_target = float(np.interp(abs_a, [25.0, 70.0], [7.0, 5.5]))
  elif mt in ('depart', 'arrive', 'new name', 'exit roundabout', 'exit rotary'):
    v_target = 0.0
  elif mt == 'off ramp':
    # Check both ramp entry angle and any sharp bend within the first 80 m of the ramp
    ramp_angle = abs_a
    if next_geom is not None and len(next_geom) >= 3:
      b_mid = chord_bearing(next_geom, from_end=False, window_m=70.0)
      if b1 is not None and b_mid is not None:
        ramp_angle = max(ramp_angle, abs(angle_diff_deg(b1, b_mid)))
    if ramp_angle >= 30.0:
      v_target = float(np.interp(ramp_angle, [30.0, 75.0, 110.0], [15.0, 8.5, 5.5]))
  elif mt in ('fork', 'merge', 'on ramp'):
    if abs_a >= 40.0:
      v_target = float(np.interp(abs_a, [40.0, 85.0], [13.0, 6.5]))
  elif mt in ('turn', 'end of road', 'continue', 'use lane'):
    if mm == 'uturn' and abs_a >= 120.0:
      v_target = 3.5
    elif abs_a >= 35.0:
      if angle > 0:
        v_target = float(np.interp(abs_a, [35.0, 55.0, 80.0, 115.0], [11.5, 8.0, 5.0, 4.0]))
      else:
        v_target = float(np.interp(abs_a, [35.0, 55.0, 80.0, 115.0], [12.0, 8.5, 5.8, 4.5]))
  return angle, v_target, exit_num


def is_clear_to_maneuver(step: dict, step_geom: np.ndarray, step_length: float,
                         along_geometry: float, turn_side: int) -> bool:
  """True when no enterable intermediate side street on turn_side (+1 right, -1 left) lies before the target maneuver."""
  if turn_side == 0:
    return True
  intersections = step.get('intersections') or []
  if not intersections:
    return True
  for ix in intersections:
    loc = ix.get('location')
    bearings = ix.get('bearings') or []
    entries = ix.get('entry') or []
    out_idx = ix.get('out')
    if loc is None or out_idx is None or out_idx >= len(bearings) or len(bearings) != len(entries):
      continue
    ix_along, ix_lat = along_path(step_geom, tuple(loc))
    if ix_lat > 20.0 or ix_along <= along_geometry + INTERVENING_MIN_AHEAD or ix_along >= step_length - INTERVENING_TARGET_MARGIN:
      continue
    out_bearing = float(bearings[out_idx])
    in_idx = ix.get('in')
    for j, (brg, can_enter) in enumerate(zip(bearings, entries, strict=True)):
      if not can_enter or j == out_idx or j == in_idx:
        continue
      delta = angle_diff_deg(out_bearing, float(brg))
      if turn_side > 0 and 25.0 <= delta <= 145.0:
        return False
      if turn_side < 0 and -145.0 <= delta <= -25.0:
        return False
  return True


def upcoming_lanes(step: dict, step_geom: np.ndarray, along_geometry: float) -> list[dict]:
  """Return Mapbox lane objects for the nearest upcoming intersection with lane info within LANE_LOOKAHEAD_M."""
  best_dist = LANE_LOOKAHEAD_M
  best_lanes: list[dict] = []
  for ix in step.get('intersections') or []:
    lanes = ix.get('lanes')
    loc = ix.get('location')
    if not lanes or loc is None:
      continue
    ix_along, ix_lat = along_path(step_geom, tuple(loc))
    ahead = ix_along - along_geometry
    if ix_lat <= 25.0 and -5.0 <= ahead <= best_dist:
      best_dist = ahead
      best_lanes = lanes
  return best_lanes


def fill_lanes(instruction, raw_lanes: list[dict]) -> None:
  if not raw_lanes:
    return
  lanes_msg = instruction.init('lanes', len(raw_lanes))
  for lane_msg, raw in zip(lanes_msg, raw_lanes, strict=True):
    dirs = [LANE_DIRECTION_MAP[d] for d in (raw.get('indications') or []) if d in LANE_DIRECTION_MAP]
    lane_msg.directions = dirs
    lane_msg.active = bool(raw.get('valid', False))
    valid_ind = raw.get('valid_indication')
    if valid_ind in LANE_DIRECTION_MAP:
      lane_msg.activeDirection = LANE_DIRECTION_MAP[valid_ind]
    elif lane_msg.active and dirs:
      lane_msg.activeDirection = dirs[0]
    else:
      lane_msg.activeDirection = 'none'


def parse_maxspeed_ms(entry: dict | None) -> float:
  if not isinstance(entry, dict) or entry.get('unknown') or entry.get('none'):
    return 0.0
  speed = entry.get('speed')
  if not isinstance(speed, (int, float)) or speed <= 0:
    return 0.0
  unit = (entry.get('unit') or 'km/h').lower()
  return float(speed * (CV.MPH_TO_MS if unit == 'mph' else CV.KPH_TO_MS))


class RouteEngine:
  def __init__(self, sm, pm, params=None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None
    self.last_accuracy = 0.0

    self.nav_destination = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step
    self.step_lengths = None
    self.route_maxspeeds = None
    self.route_coords = None
    self.route_seq = 0

    self.recompute_hold = 0
    self.reroute_counter = 0

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position, self.last_bearing = (gps.longitude, gps.latitude), gps.bearingDeg
      self.last_accuracy = float(getattr(gps, "horizontalAccuracy", 0.0) or 0.0)
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      self.recompute_hold = 0
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # Don't recompute when GPS drifts in tunnels
    if not gps_ok and self.step_idx is not None:
      return

    self.recompute_hold -= 1
    if (self.should_recompute() or new_destination != self.nav_destination) and self.recompute_hold <= 0:
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.reroute_counter = 0

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    token = self.mapbox_token
    if self.api is not None:
      token = self.api.get_token()

    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': lang,
    }
    if self.last_bearing is not None:
      params['bearings'] = f"{(self.last_bearing + 360) % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (self.last_position, destination))
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        route = r['routes'][0]
        steps = route['legs'][0]['steps']
        geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in steps]
        self._set_route_data(route, steps, geometry, step_idx=0)
      else:
        cloudlog.warning("Got empty route response")
        self.clear_route()

    except requests.exceptions.RequestException:
      cloudlog.exception("failed to get route")
      self.clear_route()

  def _set_route_data(self, route: dict, steps: list[dict], geometry: list[np.ndarray], step_idx: int) -> None:
    self.route = steps
    self.route_geometry = geometry
    self.step_lengths = [float(cumulative_distance(path)[-1]) for path in geometry]
    self.route_seq += 1
    self.step_idx = step_idx
    leg = route['legs'][0]
    maxspeeds = (leg.get('annotation') or {}).get('maxspeed')
    overview = (route.get('geometry') or {}).get('coordinates')
    if isinstance(maxspeeds, list) and isinstance(overview, list) and len(overview) == len(maxspeeds) + 1:
      self.route_maxspeeds = maxspeeds
      self.route_coords = np.array(overview, dtype=np.float64).reshape((-1, 2))
    else:
      self.route_maxspeeds = None
      self.route_coords = None

  def _current_speed_limit(self) -> float:
    if self.route_maxspeeds is None or self.route_coords is None or self.last_position is None or len(self.route_coords) < 2:
      return 0.0
    local = local_meters(self.route_coords, self.last_position)
    idx, _, lat = nearest_segment(local[:-1], local[1:], np.zeros(2))
    if lat > REROUTE_DISTANCE or idx >= len(self.route_maxspeeds):
      return 0.0
    return parse_maxspeed_ms(self.route_maxspeeds[idx])
  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)

    if self.step_idx is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.step_lengths is not None and self.last_position is not None
    step = self.route[self.step_idx]
    step_geom = self.route_geometry[self.step_idx]
    step_length = self.step_lengths[self.step_idx] if self.step_lengths[self.step_idx] > 0.0 else float(step['distance'])
    along_geometry, lateral_cur = along_path(step_geom, self.last_position)
    distance_to_maneuver_along_geometry = step_length - along_geometry

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    banners = banner_step.get('bannerInstructions') or []
    if not banners and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]
      banners = banner_step.get('bannerInstructions') or []

    # Current instruction
    instruction = msg.navInstruction
    instruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(instruction, banners, distance_to_maneuver_along_geometry)

    next_step = self.route[self.step_idx + 1] if self.step_idx + 1 < len(self.route) else None
    next_geom = self.route_geometry[self.step_idx + 1] if next_step is not None else None
    if next_step is not None:
      next_man = next_step.get('maneuver') or {}
      if not instruction.maneuverType:
        instruction.maneuverType = next_man.get('type') or ''
      if not instruction.maneuverModifier:
        instruction.maneuverModifier = next_man.get('modifier') or ''

    angle, v_turn, exit_num = compute_maneuver_geometry(step_geom, next_geom, next_step,
                                                        instruction.maneuverType, instruction.maneuverModifier)
    instruction.maneuverId = (self.route_seq << 16) | (self.step_idx + 1)
    instruction.maneuverAngle = angle
    instruction.maneuverSpeed = v_turn
    instruction.maneuverExit = exit_num
    turn_side = 1 if 'right' in instruction.maneuverModifier else (-1 if 'left' in instruction.maneuverModifier else 0)
    instruction.clearToManeuver = is_clear_to_maneuver(step, step_geom, step_length, along_geometry, turn_side)
    if self.last_accuracy > 0.0:
      instruction.gpsAccuracy = float(self.last_accuracy)

    # 2nd upcoming maneuver lookahead for chained turns / short off-ramp -> turn sequences
    if next_step is not None and next_geom is not None and self.step_idx + 2 < len(self.route):
      next_len = self.step_lengths[self.step_idx + 1] if self.step_lengths[self.step_idx + 1] > 0.0 else float(next_step['distance'])
      d2 = distance_to_maneuver_along_geometry + next_len
      if 0.0 < d2 <= SECOND_MANEUVER_LOOKAHEAD_M:
        step2 = self.route[self.step_idx + 2]
        geom2 = self.route_geometry[self.step_idx + 2]
        man2 = step2.get('maneuver') or {}
        _, v_turn2, _ = compute_maneuver_geometry(next_geom, geom2, step2, man2.get('type') or '', man2.get('modifier') or '')
        if v_turn2 > 0.5:
          instruction.secondManeuverDistance = float(d2)
          instruction.secondManeuverSpeed = float(v_turn2)

    fill_lanes(instruction, upcoming_lanes(step, step_geom, along_geometry))
    speed_limit = self._current_speed_limit()
    if speed_limit > 0.0:
      instruction.speedLimit = speed_limit

    # Populate upcoming maneuvers
    upcoming = []
    cum_dist = distance_to_maneuver_along_geometry
    for j in range(self.step_idx + 1, min(len(self.route), self.step_idx + 1 + MAX_UPCOMING_MANEUVERS)):
      s_man = self.route[j].get('maneuver') or {}
      m_type = s_man.get('type') or ''
      m_mod = s_man.get('modifier') or ''
      if j == self.step_idx + 1 and not m_type:
        m_type, m_mod = instruction.maneuverType, instruction.maneuverModifier
      upcoming.append((max(cum_dist, 0.0), m_type, m_mod))
      cum_dist += self.step_lengths[j] if self.step_lengths[j] > 0.0 else float(self.route[j]['distance'])
    if upcoming:
      mans = instruction.init('allManeuvers', len(upcoming))
      for m_msg, (dist_m, m_type, m_mod) in zip(mans, upcoming, strict=True):
        m_msg.distance = dist_m
        m_msg.type = m_type
        m_msg.modifier = m_mod

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = max(0., min(1., 1.0 - along_geometry / max(step_length, 1.0)))
    future = self.route[self.step_idx + 1:]
    instruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    instruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

    # Transition to next route segment: either passed straight through, or turned cleanly onto next_step
    turned_onto_next = False
    if next_geom is not None and distance_to_maneuver_along_geometry < 18.0:
      along_next, lateral_next = along_path(next_geom, self.last_position)
      turned_onto_next = (along_next > NEXT_STEP_ADVANCE_ALONG and
                          lateral_next < NEXT_STEP_ADVANCE_LATERAL and
                          lateral_next + NEXT_STEP_ADVANCE_MARGIN < lateral_cur)

    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD or turned_onto_next:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")

        # Clear route if driving away from destination
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.clear_route()

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.step_lengths = None
    self.route_maxspeeds = None
    self.route_coords = None
    self.step_idx = None
    self.nav_destination = None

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

    # TODO: Check for going wrong way in segment
    if lat_cur > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
