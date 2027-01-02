"""Local route summaries, independent of network access and upload settings."""

import bz2
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import fastcapnp as capnp
import zstandard as zstd

from openpilot.cereal import log as capnp_log
from openpilot.common.hardware.hw import Paths
from openpilot.common.realtime import Ratekeeper, set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import atomic_write

ROUTE_FILES = {"qlog", "qlog.zst", "qcamera.mp4", "rlog", "rlog.zst", "fcamera.mp4", "ecamera.mp4", "dcamera.mp4"}
ROUTE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+--[0-9]+$")


def clear_stale_locks(root: str | Path) -> bool:
  # Snapshot first. A logger starting after the process check creates a new route
  # outside this list. Never remove locks while an existing logger is running.
  locks = [path for path in Path(root).glob("*/*.lock")
           if ROUTE_SEGMENT_RE.fullmatch(path.parent.name) and not path.parent.is_symlink()]
  if not locks:
    return True
  if subprocess.run(["pgrep", "-x", "loggerd"], stdout=subprocess.DEVNULL, check=False).returncode != 1:
    return False
  for path in locks:
    path.unlink(missing_ok=True)
  return True

ROUTE = re.compile(r"^([0-9a-f]{8}--[0-9a-f]{10})--(\d+)$")
# Increase this when segment_summary changes its result. All logs are then parsed again.
PARSER_VERSION = 2
# A directory change in the same clock tick as a listing leaves the directory time unchanged.
# Trust a listing only when the directory time stayed the same for this long.
SETTLE_SECONDS = 3
# Look at every directory again after this many passes. This finds a change in a closed segment,
# and a change with no new directory time.
RECHECK_PASSES = 30


def summary_path(root, route):
  return Path(root) / '.summaries' / f'{route}.json'


def storage_path(route):
  """The object path of a recording summary in Asius storage (api/schema/storage.ts)."""
  return f'recordings/{route}/summary.json'


def repository_url(remote):
  if not remote or len(remote) > 1000:
    return None
  value = remote.strip()
  if '://' not in value:
    value = re.sub(r'^(?:[^/@]+@)?([^/:]+):', r'\1/', value)
    value = 'https://' + value
  try:
    url = urlsplit(value)
    host = url.hostname
    path = url.path.strip('/').removesuffix('.git')
    if url.scheme not in ('http', 'https', 'git', 'ssh') or not host or '.' not in host:
      return None
    if not re.fullmatch(r'[a-zA-Z0-9.-]+', host) or not re.fullmatch(r'[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)+', path):
      return None
    if any(part in ('.', '..') for part in path.split('/')):
      return None
    value = f'https://{host}/{path}'
    return value if len(value) <= 200 else None
  except ValueError:
    return None


def init_info(init):
  info = {}
  for key, value in (
    ('openpilotVersion', init.version), ('gitBranch', init.gitBranch),
    ('gitCommit', init.gitCommit), ('gitSrcCommit', init.gitSrcCommit),
    ('deviceType', str(init.deviceType)), ('gitRemote', repository_url(init.gitRemote)),
  ):
    if isinstance(value, str) and value.strip() and len(value) <= 200 and not (key == 'deviceType' and value == 'unknown'):
      info[key] = value.strip()
  return info


def save_json(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with atomic_write(str(path), overwrite=True) as stream:
    json.dump(value, stream, separators=(',', ':'), allow_nan=False)
    stream.flush()
    os.fsync(stream.fileno())


_ZSTD = zstd.ZstdDecompressor()
_ENCODE_IDX_PRIORITY = {
  'narrowRoadEncodeIdx': 0,
  'qNarrowRoadEncodeIdx': 0,
  'wideRoadEncodeIdx': 1,
  'cabinEncodeIdx': 2,
}


def _read_log_bytes(path: str | Path) -> bytes:
  """Read and decompress local rlog/qlog files directly without importing tools.lib.logreader."""
  file_path = Path(path)
  dat = file_path.read_bytes()
  if file_path.suffix == ".bz2" or dat.startswith(b"BZh9"):
    return bz2.decompress(dat)
  if file_path.suffix == ".zst" or dat.startswith(b"\x28\xb5\x2f\xfd"):
    with _ZSTD.stream_reader(dat, read_size=1 << 20) as reader:
      return reader.read()
  return dat


def segment_summary(path):
  first_ns = last_ns = None
  wall = origin = None
  speed = enabled = None
  speed_t = state_t = None
  meters = engaged = 0.0
  have_speed = have_state = False
  start_location = end_location = None
  ended = False
  estimated = True
  video_origin = None
  video_priority = 3
  coords = []
  intervals = []
  prev_state_kind = prev_alert = prev_severity = None
  info = {}

  def detail(name, value):
    if isinstance(value, str) and value.strip() and len(value) <= 200:
      info.setdefault(name, value.strip())

  dat = _read_log_bytes(path)
  try:
    for event in capnp_log.Event.read_multiple_bytes(dat):
      ts_ns = event.logMonoTime
      kind = event.which()
      if kind != 'initData':
        if first_ns is None or ts_ns < first_ns:
          first_ns = ts_ns
        if last_ns is None or ts_ns > last_ns:
          last_ns = ts_ns
      if kind == 'carState':
        timestamp = ts_ns / 1e9
        if speed is not None and speed_t is not None and math.isfinite(speed):
          dt = timestamp - speed_t
          if 0 <= dt <= 2:
            if speed > 0:
              meters += speed * dt
            have_speed = True
        speed, speed_t = event.carState.vEgo, timestamp
      elif kind == 'selfdriveState':
        timestamp = ts_ns / 1e9
        if state_t is not None:
          dt = timestamp - state_t
          if 0 <= dt <= 2:
            if enabled:
              engaged += dt
            have_state = True
        else:
          dt = -1.0
        state = event.selfdriveState
        if str(state.alertSize) != 'none':
          t1, t2 = state.alertText1, state.alertText2
          alert = f'{t1}\n{t2}' if t1 and t2 else (t1 or t2 or '')
        else:
          alert = ''
        if alert:
          cur_kind = 'alert'
          cur_severity = 'critical' if str(state.alertStatus) == 'critical' else 'warning'
        else:
          cur_kind = 'engaged' if state.enabled and str(state.state) != 'overriding' else 'disengaged'
          cur_severity = None
        if prev_state_kind is not None and 0 < dt <= 2:
          if (intervals and intervals[-1]['end'] == state_t and intervals[-1]['state'] == prev_state_kind
              and intervals[-1].get('alert') == (prev_alert or None) and intervals[-1].get('severity') == prev_severity):
            intervals[-1]['end'] = timestamp
          else:
            item = {'start': state_t, 'end': timestamp, 'state': prev_state_kind}
            if prev_alert:
              item['alert'] = prev_alert
              item['severity'] = prev_severity
            intervals.append(item)
        prev_state_kind, prev_alert, prev_severity = cur_kind, alert, cur_severity
        enabled, state_t = state.enabled, timestamp
      elif kind == 'gpsLocationExternal' or kind == 'gpsLocation':
        gps = event.gpsLocationExternal if kind == 'gpsLocationExternal' else event.gpsLocation
        if (gps.hasFix and math.isfinite(gps.latitude) and math.isfinite(gps.longitude)
            and -90 <= gps.latitude <= 90 and -180 <= gps.longitude <= 180 and 0 <= gps.horizontalAccuracy <= 100):
          timestamp = ts_ns / 1e9
          location = {'latitude': gps.latitude, 'longitude': gps.longitude}
          if start_location is None:
            start_location = location
          end_location = location
          if not coords or timestamp - coords[-1][0] >= 1:
            coords.append([timestamp, round(gps.latitude, 6), round(gps.longitude, 6)])
          if gps.unixTimestampMillis >= 1577836800000 and origin is not None:
            wall = gps.unixTimestampMillis - (timestamp - origin) * 1000
            estimated = False
      elif kind == 'initData':
        for key, value in init_info(event.initData).items():
          detail(key, value)
        value = event.initData.wallTimeNanos / 1e6
        if value >= 1577836800000:
          wall, origin = value, ts_ns / 1e9
      elif kind == 'carParams':
        detail('carFingerprint', event.carParams.carFingerprint)
        detail('carBrand', event.carParams.brand)
      elif (priority := _ENCODE_IDX_PRIORITY.get(kind)) is not None:
        if priority < video_priority:
          index = getattr(event, kind)
          video_origin = index.timestampEof / 1e9 - index.segmentId / 20
          video_priority = priority
      elif kind == 'sentinel' and str(event.sentinel.type) == 'endOfRoute':
        ended = True
  except capnp.KjException:
    pass
  first = first_ns / 1e9 if first_ns is not None else None
  last = last_ns / 1e9 if last_ns is not None else None
  # Match the video clock. initData repeats the route start in every segment.
  base = video_origin if video_origin is not None else first
  if base is not None:
    coords = [[round(max(0, t - base), 3), lat, lon] for t, lat, lon in coords if t >= base]
    intervals = [{**item, 'start': round(max(0, item['start'] - base), 3), 'end': round(item['end'] - base, 3)} for item in intervals if item['end'] > base]
  return {
    'coords': coords,
    'events': intervals,
    'startTime': round(wall) if wall is not None else None,
    'durationSeconds': max(0, last - base) if base is not None and last is not None else None,
    'distanceMeters': meters if have_speed else None,
    'engagedSeconds': engaged if have_state else None,
    'startLocation': start_location,
    'endLocation': end_location,
    'ended': ended,
    'timeEstimated': estimated,
    'info': info,
  }


def recorded_files(folder):
  """The uploadable files of a closed segment folder and their sizes."""
  files = {}
  try:
    with os.scandir(folder) as entries:
      for entry in entries:
        if entry.name in ROUTE_FILES and entry.is_file(follow_symlinks=False):
          files[entry.name] = entry.stat(follow_symlinks=False).st_size
  except OSError:
    pass
  return files


def recording_summary(route, parts, status, timed):
  """The Asius recording summary (api/schema/storage.ts RecordingSummary). openpilot drive values are in `data`."""
  values = [part for _, part in parts]
  start = timed['startTime']
  ends = [segment * 60 + part['durationSeconds'] for segment, part in parts if part['durationSeconds'] is not None]
  duration = round(max(ends), 3) if ends else None
  files = [{'file': f'{segment}/{name}', 'size': size} for segment, part in parts for name, size in sorted(part.get('files', {}).items())]
  coords = [[round(t + segment * 60, 3), lat, lon] for segment, part in parts for t, lat, lon in part.get('coords', [])]
  events: list[dict] = []
  for segment, part in parts:
    for event in part.get('events', []):
      item = {**event, 'start': round(event['start'] + segment * 60, 3), 'end': round(event['end'] + segment * 60, 3)}
      previous = events[-1] if events else None
      if previous and 0 <= item['start'] - previous['end'] < 0.05 and all(previous.get(k) == item.get(k) for k in ('state', 'alert', 'severity')):
        previous['end'] = item['end']
      else:
        events.append(item)
  data = {
    'info': {key: value for part in reversed(values) for key, value in part.get('info', {}).items()},
    'coords': coords,
    'events': events,
    'startLocation': next((p['startLocation'] for p in values if p['startLocation']), None),
    'endLocation': next((p['endLocation'] for p in reversed(values) if p['endLocation']), None),
  }
  for field in ('distanceMeters', 'engagedSeconds'):
    valid = [part[field] for part in values if part[field] is not None]
    data[field] = round(sum(valid), 3) if valid else None
  latitudes, longitudes = [c[1] for c in coords], [c[2] for c in coords]
  return {
    'v': 1,
    'recordingId': route,
    'program': 'openpilot',
    'status': status,
    'startTime': start,
    'timeEstimated': timed.get('timeEstimated', True),
    'endTime': round(start + duration * 1000) if start is not None and duration is not None else None,
    'durationSeconds': duration,
    'sizeBytes': sum(int(file['size']) for file in files),
    'files': files,
    'bounds': {'west': min(longitudes), 'south': min(latitudes), 'east': max(longitudes), 'north': max(latitudes)} if coords else None,
    'data': data,
  }


def segment_folders(root):
  """List the log root. Return the segments of each route, and the other folders that can hold recording locks."""
  routes: dict[str, list[tuple[int, str]]] = {}
  others = []
  with os.scandir(root) as entries:
    for entry in entries:
      match = ROUTE.fullmatch(entry.name)
      if not (match or ROUTE_SEGMENT_RE.fullmatch(entry.name)) or not entry.is_dir(follow_symlinks=False):
        continue
      if match:
        routes.setdefault(match[1], []).append((int(match[2]), entry.path))
      else:
        others.append(entry.path)
  return {route: sorted(segments) for route, segments in routes.items()}, others


def segment_state(folder):
  """Return if a segment is still being written, and the name, size and time of its finished log."""
  try:
    names = os.listdir(folder)
  except OSError:
    names = []
  if any(name.endswith('.lock') for name in names):
    return True, None
  for name in ('qlog.zst', 'qlog', 'rlog.zst'):
    if name in names:
      try:
        status = os.stat(os.path.join(folder, name))
      except OSError:
        continue
      if stat.S_ISREG(status.st_mode) and status.st_size > 0:
        return False, (name, status.st_size, status.st_mtime_ns)
  return False, None


def summary_files(directory):
  """Return the file name endings present for each route in the summary directory."""
  files: dict[str, set[str]] = {}
  try:
    names = os.listdir(directory)
  except OSError:
    names = []
  for name in names:
    route, _, ending = name.rpartition('.')
    files.setdefault(route, set()).add(ending)
  return files


def load_segments(value):
  """Return saved summaries and fingerprints from a versioned .segments document."""
  if not isinstance(value, dict) or value.get('version') != PARSER_VERSION or not isinstance(value.get('segments'), dict):
    return {}, {}
  summaries, fingerprints = {}, {}
  for segment, entry in value['segments'].items():
    if not isinstance(entry, dict) or not isinstance(entry.get('summary'), dict) or not isinstance(entry.get('fingerprint'), list):
      continue
    summaries[segment] = entry['summary']
    fingerprints[segment] = entry['fingerprint']
  return summaries, fingerprints


def process_name(pid):
  try:
    with open(f'/proc/{pid}/comm', 'rb') as stream:
      return stream.read()
  except OSError:
    return None


class SummaryCollector:
  def __init__(self, root):
    self.root = Path(root)
    self.passes = 0
    self.logger_pid = None
    # Directory path -> (directory time, first time seen with it, value read from the directory or None).
    self.directories = {}
    # Route -> what the last full pass saw, if its status ignores the logger, and the logger state then.
    self.routes = {}
    # Route -> logs parsed in this run and not saved yet. A failed save must not parse them again.
    self.unsaved = {}
    # Avoid reparsing the route summary dictionaries on every collector pass.
    self.route_json_cache: dict[Path, tuple[tuple[int, int], Any]] = {}

  def read_route_json(self, path):
    path = Path(path)
    try:
      st = path.stat()
    except OSError:
      self.route_json_cache.pop(path, None)
      return None
    fingerprint = (st.st_mtime_ns, st.st_size)
    cached = self.route_json_cache.get(path)
    if cached is not None and cached[0] == fingerprint:
      return cached[1]
    try:
      value = json.loads(path.read_text())
    except (OSError, ValueError):
      value = None
    self.route_json_cache[path] = (fingerprint, value)
    return value

  def write_route_json(self, path, value):
    path = Path(path)
    save_json(path, value)
    st = path.stat()
    self.route_json_cache[path] = ((st.st_mtime_ns, st.st_size), value)

  def cached(self, path, read, recheck=False):
    """Return read(path). Read again only when the directory time changed, or for a recheck."""
    try:
      changed = os.stat(path).st_mtime_ns
    except OSError:
      changed = None
    now = time.monotonic()
    known = self.directories.get(path)
    if known is None or known[0] != changed:
      known = self.directories[path] = (changed, now, None)
    elif known[2] is not None and not recheck:
      return known[2]
    value = read(path)
    self.directories[path] = (changed, known[1], value if now - known[1] >= SETTLE_SECONDS else None)
    return value

  def folder_state(self, folder, recheck=False):
    """Return segment_state(folder). A closed segment with a finished log is looked at again only for a recheck."""
    known = self.directories.get(folder)
    if known is not None and known[2] is not None and known[2][1] is not None and not recheck:
      return known[2]
    return self.cached(folder, segment_state, recheck)

  def logger_running(self, search):
    """Tell if a process named loggerd exists. A search gives the answer of `pgrep -x loggerd` without a new process."""
    if sys.platform != 'linux':
      return search and subprocess.run(['pgrep', '-x', 'loggerd'], stdout=subprocess.DEVNULL, check=False).returncode != 1
    # Look at the last known process first. Search all processes only when it is gone.
    if self.logger_pid is None or process_name(self.logger_pid) != b'loggerd\n':
      names = os.listdir('/proc') if search else []
      self.logger_pid = next((pid for pid in names if pid.isdigit() and process_name(pid) == b'loggerd\n'), None)
    return self.logger_pid is not None

  def update(self):
    recheck = self.passes % RECHECK_PASSES == 0
    self.passes += 1
    root, summaries = str(self.root), str(self.root / '.summaries')
    routes, others = self.cached(root, segment_folders, recheck)
    files = self.cached(summaries, summary_files, recheck)
    folders = [folder for segments in routes.values() for _, folder in segments] + others
    # Routes with no folder left still have a summary to keep.
    routes = {**routes, **{route: [] for route, endings in files.items()
                           if 'segments' in endings and route not in routes and ROUTE.fullmatch(route + '--0')}}
    states = {folder: self.folder_state(folder, recheck) for folder in folders}
    locked = any(active for active, _ in states.values())
    # A running logger keeps a lock file in its segment. Search /proc only when locks exist or a route status depends on loggerd.
    needs_logger_check = locked or (recheck and (not self.routes or any(not entry[1] for entry in self.routes.values())))
    idle = not self.logger_running(needs_logger_check)
    if idle and locked:
      clear_stale_locks(self.root)
      states = {folder: self.folder_state(folder) for folder in folders}
    for route in self.routes.keys() - routes.keys():
      del self.routes[route]
    if recheck:
      for path in self.directories.keys() - states.keys() - {root, summaries}:
        del self.directories[path]
    for route, segments in routes.items():
      endings = files.get(route, set())
      if 'deleted' in endings:
        continue
      # Do the work below only when the route changed, or when the logger state changes its status.
      seen = (segments, [states[folder] for _, folder in segments], endings)
      last = self.routes.pop(route, None)
      if last is not None and last[0] == seen and (last[1] or last[2] == idle):
        self.routes[route] = last
        continue
      state_path = summary_path(self.root, route).with_suffix('.segments')
      saved, parsed = load_segments(self.read_route_json(state_path))
      saved_changed = False
      previous_parsed = dict(parsed)
      unsaved = self.unsaved.setdefault(route, {})
      active = failed = False
      for segment, folder in segments:
        writing, fingerprint = states[folder]
        if writing:
          active = True
          continue
        if fingerprint is None:
          continue
        key = str(segment)
        if key in saved and parsed.get(key) == list(fingerprint):
          continue
        if unsaved.get(key, (None,))[0] != fingerprint:
          try:
            unsaved[key] = (fingerprint, {**segment_summary(os.path.join(folder, fingerprint[0])), 'files': recorded_files(folder)})
          except Exception:
            cloudlog.exception('route summary log parse failed')
            failed = True
            continue
        part = unsaved[key][1]
        merged = {**part, 'info': {**saved.get(key, {}).get('info', {}), **part['info']}}
        if saved.get(key) != merged:
          saved[key] = merged
          saved_changed = True
        parsed[key] = list(fingerprint)
      if saved_changed or parsed != previous_parsed:
        self.write_route_json(state_path, {
          'version': PARSER_VERSION,
          'segments': {
            key: {'fingerprint': parsed[key], 'summary': value}
            for key, value in saved.items() if key in parsed
          },
        })
      del self.unsaved[route]
      parts = sorted((int(segment), value) for segment, value in saved.items())
      # A failed log is tried again in the next pass.
      done = None if failed else (seen, active or not parts or parts[-1][1]['ended'], idle)
      if not parts:
        if done is not None:
          self.routes[route] = done
        continue
      values = [part for _, part in parts]
      # initData is a route-start timestamp repeated in every segment.
      timed = next((part for part in values if part['startTime'] is not None and not part.get('timeEstimated', True)), values[0])
      summary = recording_summary(route, parts, 'complete' if not active and (idle or values[-1]['ended']) else 'recording', timed)
      path = summary_path(self.root, route)
      old = self.read_route_json(path)
      if old != summary:
        self.write_route_json(path, summary)
      if done is not None:
        self.routes[route] = done


def main():
  # Summaries can wait. Do not take processor time from driving processes.
  os.nice(19)
  try:
    set_core_affinity([0, 1, 2, 3])
  except Exception:
    cloudlog.exception('failed to set core affinity')

  collector = SummaryCollector(Paths.log_root())
  rk = Ratekeeper(0.5, print_delay_threshold=None)
  while True:
    try:
      collector.update()
    except Exception:
      cloudlog.exception('route summary failed')
    rk.keep_time()


if __name__ == '__main__':
  main()
