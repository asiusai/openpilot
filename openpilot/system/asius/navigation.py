"""Device-owned navigation destinations, routes and route previews, shared by authorized app transports."""
import base64
import fcntl
import gzip
import hashlib
import json
import math
import os
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.utils import atomic_write
from openpilot.system.asius.http_proxy import CHUNK_BYTES, MAX_ROUTE_BYTES, request_json

RECENT_DESTINATIONS = "NavRecentDestinations"
MAX_RECENT_DESTINATIONS = 20
PREVIEW_SECONDS = 300
MAX_PREVIEWS = 4
_ROUTE_LOCK = threading.RLock()


def _destination(latitude, longitude, name, address):
  if any(type(value) not in (int, float) or not math.isfinite(value) for value in (latitude, longitude)):
    raise ValueError("Invalid destination coordinates")
  if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
    raise ValueError("Invalid destination coordinates")
  if not isinstance(name, str) or not 1 <= len(name.strip()) <= 256:
    raise ValueError("Invalid destination name")
  if not isinstance(address, str) or len(address.strip()) > 1024:
    raise ValueError("Invalid destination address")
  return {"latitude": latitude, "longitude": longitude, "name": name.strip(), "address": address.strip()}


def read_recent(params):
  try:
    saved = params.get(RECENT_DESTINATIONS)
  except (ValueError, UnicodeError):
    return []
  recent = []
  for place in saved if isinstance(saved, list) else []:
    try:
      place = _destination(**place)
      if not any((item["latitude"], item["longitude"]) == (place["latitude"], place["longitude"]) for item in recent):
        recent.append(place)
    except (TypeError, ValueError):
      continue
    if len(recent) == MAX_RECENT_DESTINATIONS:
      break
  return recent


@contextmanager
def history_lock(params):
  # Relay and Bluetooth run in separate processes. Keep their updates serialized.
  with (Path(params.get_param_path()).parent / ".nav-history.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def getRecentNavigationDestinations():
  return read_recent(Params())


def setNavigationDestination(destination: dict | None = None) -> None:
  params = Params()
  if destination is None:
    params.remove("NavDestination")
    return
  place = _destination(destination["latitude"], destination["longitude"], destination["name"], destination["address"])
  preview_revision = destination.get("previewRevision")
  route_index = destination.get("routeIndex")
  with history_lock(params):
    request = {**place, "requestId": secrets.token_hex(16)}
    selected = None
    if preview_revision is not None or route_index is not None:
      selected = PreviewStore(params).select(preview_revision, route_index, request)
    recent = [item for item in read_recent(params) if (item["latitude"], item["longitude"]) != (place["latitude"], place["longitude"])]
    params.put(RECENT_DESTINATIONS, [place, *recent][:MAX_RECENT_DESTINATIONS], block=True)
    params.put_bool("NavigationEnabled", True, block=True)
    params.put("NavDestination", request, block=True)
    if selected is not None:
      route, origin = selected
      RouteStore(params).publish(request, route=route, origin=origin, last_known=True)


def searchNavigation(query, session, latitude=None, longitude=None, language="en"):
  if not isinstance(query, str) or not 3 <= len(query.strip()) <= 256:
    raise ValueError("Invalid search")
  if not isinstance(session, str) or not 1 <= len(session) <= 128:
    raise ValueError("Invalid search session")
  if not isinstance(language, str) or not 2 <= len(language) <= 8 or not language.replace("-", "").isalpha():
    raise ValueError("Invalid language")
  params = {"q": query, "session": session, "limit": "6", "language": language}
  if latitude is not None or longitude is not None:
    point = _destination(latitude, longitude, "Search", "")
    params["near"] = f'{point["longitude"]:.6f},{point["latitude"]:.6f}'
  result = request_json("/search", params, max_bytes=256 * 1024)
  # The app method keeps its result names: mapbox_id is the Asius place ID.
  return {"suggestions": [{"mapbox_id": item["id"], "name": item["name"], "full_address": item["address"]} for item in result.get("suggestions", [])[:6]]}


def retrieveNavigationLocation(mapboxId, session):
  from urllib.parse import quote
  if not isinstance(mapboxId, str) or not 1 <= len(mapboxId) <= 2048:
    raise ValueError("Invalid location")
  if not isinstance(session, str) or not 1 <= len(session) <= 128:
    raise ValueError("Invalid search session")
  result = request_json(f"/places/{quote(mapboxId, safe='')}", {"session": session}, max_bytes=256 * 1024)
  point = _destination(result["latitude"], result["longitude"], "Location", "")
  return {"latitude": point["latitude"], "longitude": point["longitude"]}


def validate_chunk_request(revision, offset):
  if not isinstance(revision, str) or len(revision) != 64 or any(c not in "0123456789abcdef" for c in revision):
    raise ValueError("Invalid route revision")
  if type(offset) is not int or offset < 0 or offset % CHUNK_BYTES:
    raise ValueError("Invalid route offset")


def route_chunk(revision, offset, data):
  if offset >= len(data):
    raise ValueError("Invalid route offset")
  part = data[offset:offset + CHUNK_BYTES]
  return {"revision": revision, "offset": offset, "total": len(data), "chunk": base64.b64encode(part).decode(),
          "nextOffset": offset + len(part), "done": offset + len(part) == len(data)}


def write_bytes(path, data):
  path.parent.mkdir(parents=True, exist_ok=True)
  with atomic_write(str(path), 'wb', overwrite=True) as f:
    f.write(data)


@contextmanager
def route_lock(root: Path):
  root.mkdir(parents=True, exist_ok=True)
  with _ROUTE_LOCK, (root / ".route.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


class RouteStore:
  def __init__(self, params=None):
    self.params = params if params is not None else Params()
    self.root = Path(self.params.get_param_path()).parent / "navigation"
    self.flash_position_path = self.root / "position.json"
    self.shm_position_path = Path(Paths.shm_path()) / "asius-navigation-position.json"
    try:
      self._last_flash_position = self._valid_position(json.loads(self.flash_position_path.read_bytes()))
      age = max(0.0, time.time_ns() / 1e9 - self.flash_position_path.stat().st_mtime)
      self._last_flash_save = time.monotonic() - age
    except (OSError, ValueError):
      self._last_flash_position = None
      self._last_flash_save = float("-inf")

  def read(self):
    try:
      state = json.loads((self.root / "state.json").read_bytes())
      return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
      return {}

  def state(self):
    destination = self.params.get("NavDestination")
    if not destination:
      position = self.position()
      if position is None:
        return {"status": "idle"}
      return {"status": "idle", "origin": {"longitude": position[0], "latitude": position[1]}, "lastKnown": True}
    state = self.read()
    if state.get("destination") != destination:
      return {"status": "loading", "destination": destination}
    return state

  def publish(self, destination, *, route=None, status="ready", origin=None, last_known=False, error=None):
    # A slow HTTP reply must never replace a newer destination or cancellation.
    with route_lock(self.root):
      if self.params.get("NavDestination") != destination:
        return False
      state = {"destination": destination, "status": status, "origin": origin, "lastKnown": last_known, "publishedAt": time.monotonic()}
      if error:
        state["error"] = error
      old = self.read()
      if route is None and {k: v for k, v in old.items() if k != "publishedAt"} == {k: v for k, v in state.items() if k != "publishedAt"}:
        return True
      if route is not None:
        data = json.dumps(route, separators=(",", ":"), allow_nan=False).encode()
        if len(data) > MAX_ROUTE_BYTES:
          raise ValueError("Route is too large")
        packed = gzip.compress(data, mtime=0)
        if len(packed) > MAX_ROUTE_BYTES:
          raise ValueError("Route is too large")
        revision = hashlib.sha256(packed).hexdigest()
        write_bytes(self.root / f"{revision}.gz", packed)
        state.update(revision=revision, bytes=len(packed))
      write_bytes(self.root / "state.json", json.dumps(state, separators=(",", ":")).encode())
      # Readers request a revision on every chunk and retry after a route change.
      for path in self.root.glob("*.gz"):
        if path.stem != state.get("revision"):
          path.unlink(missing_ok=True)
      return True

  def chunk(self, revision, offset=0):
    validate_chunk_request(revision, offset)
    with route_lock(self.root):
      state = self.state()
      if state.get("revision") != revision:
        raise ValueError("Route changed")
      data = (self.root / f"{revision}.gz").read_bytes()
      return route_chunk(revision, offset, data)

  @staticmethod
  def _valid_position(position):
    if (isinstance(position, list) and len(position) == 2 and
        all(type(value) in (int, float) and math.isfinite(value) for value in position) and
        abs(position[0]) <= 180 and abs(position[1]) <= 90):
      return position
    return None

  def save_position(self, position, *, force: bool = False):
    encoded = json.dumps(position, separators=(",", ":"), allow_nan=False).encode()
    write_bytes(self.shm_position_path, encoded)
    now = time.monotonic()
    previous = self._last_flash_position
    if previous is None:
      moved = float("inf")
    else:
      latitude = (position[1] + previous[1]) / 2
      moved = math.hypot((position[0] - previous[0]) * math.cos(math.radians(latitude)),
                         position[1] - previous[1]) * 111320
    if force or previous is None or (moved >= 100 and now - self._last_flash_save >= 60):
      write_bytes(self.flash_position_path, encoded)
      self._last_flash_position = list(position)
      self._last_flash_save = now

  def position(self):
    for path in (self.shm_position_path, self.flash_position_path):
      try:
        position = self._valid_position(json.loads(path.read_bytes()))
        if position is not None:
          return position
      except (OSError, ValueError):
        pass
    return None


def getNavigationRoute(revision, offset=0, preview=False):
  if preview:
    return PreviewStore(Params()).chunk(revision, offset)
  return RouteStore().chunk(revision, offset)


class PreviewStore:
  # Device-calculated route choices. Browsing never replaces active guidance.
  def __init__(self, params):
    self.routes = RouteStore(params)
    self.root = self.routes.root / "previews"
    self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

  @contextmanager
  def lock(self):
    self.root.mkdir(parents=True, exist_ok=True)
    with (self.root / ".lock").open("a") as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      yield

  def read(self, revision):
    validate_chunk_request(revision, 0)
    try:
      meta = json.loads((self.root / f"{revision}.json").read_bytes())
      if meta["boot"] == self.boot and 0 <= time.monotonic() - meta["created"] < PREVIEW_SECONDS:
        return meta
    except (OSError, ValueError, KeyError):
      pass
    raise ValueError("Route preview expired. Refresh the routes.")

  def save(self, place, origin, routes):
    if not routes:
      raise ValueError("No driving route found for this destination.")
    # The provider can return fewer alternatives. Never fabricate another route.
    routes = routes[:3]
    for route in routes:
      if not route.get("legs") or not route["legs"][0].get("steps") or len(route["geometry"]["coordinates"]) < 2:
        raise ValueError("Invalid route response")
    data = json.dumps({"routes": routes}, separators=(",", ":"), allow_nan=False).encode()
    packed = gzip.compress(data, mtime=0)
    if max(len(data), len(packed)) > MAX_ROUTE_BYTES:
      raise ValueError("Route preview is too large")
    revision = hashlib.sha256(packed).hexdigest()
    meta = {"destination": place, "origin": origin, "created": time.monotonic(), "boot": self.boot}
    with self.lock():
      write_bytes(self.root / f"{revision}.gz", packed)
      write_bytes(self.root / f"{revision}.json", json.dumps(meta).encode())
      others = sorted((p for p in self.root.glob("*.gz") if p.stem != revision), key=lambda p: p.stat().st_mtime, reverse=True)
      for path in others[MAX_PREVIEWS - 1:]:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
    return {"revision": revision, "origin": {"longitude": origin[0], "latitude": origin[1]}, "lastKnown": True}

  def chunk(self, revision, offset):
    validate_chunk_request(revision, offset)
    with self.lock():
      self.read(revision)
      return route_chunk(revision, offset, (self.root / f"{revision}.gz").read_bytes())

  def select(self, revision, index, request):
    import numpy as np
    from openpilot.selfdrive.navigation.route import along_path
    if type(index) is not int or not 0 <= index < 3:
      raise ValueError("Invalid route selection")
    with self.lock():
      meta = self.read(revision)
      if any(request.get(key) != value for key, value in meta["destination"].items()):
        raise ValueError("Route preview destination changed")
      current = self.routes.position()
      origin = meta["origin"]
      routes = json.loads(gzip.decompress((self.root / f"{revision}.gz").read_bytes()))["routes"]
      if index >= len(routes):
        raise ValueError("Invalid route selection")
      route = routes[index]
      moved = current is None or math.hypot((current[0] - origin[0]) * math.cos(math.radians(origin[1])), current[1] - origin[1]) * 111320 > 100
      if current is None or (moved and along_path(np.asarray(route["geometry"]["coordinates"]), current)[1] > 25):
        raise ValueError("Device position changed. Refresh the routes.")
      write_bytes(self.routes.root / "selected.json", json.dumps({"request": request, "route": route}).encode())
      return route, {"longitude": origin[0], "latitude": origin[1]}

  def take_selected(self, request):
    # The initial route must use the exact choice. Later reroutes use current GPS.
    with self.lock():
      path = self.routes.root / "selected.json"
      try:
        selected = json.loads(path.read_bytes())
      except (OSError, ValueError):
        return None
      if selected.get("request") != request:
        return None
      path.unlink(missing_ok=True)
      return selected["route"]


def previewNavigation(latitude, longitude, name, address):
  place = _destination(latitude, longitude, name, address)
  store = PreviewStore(Params())
  origin = store.routes.position()
  if origin is None:
    raise ValueError("Waiting for device GPS. Try again when a position is available.")
  language = (store.routes.params.get("LanguageSetting") or "en").replace("main_", "")
  result = request_json("/directions", {
    "from": f'{origin[0]:.6f},{origin[1]:.6f}', "to": f'{place["longitude"]:.6f},{place["latitude"]:.6f}', "alternatives": "true", "language": language,
  })
  return store.save(place, origin, result.get("routes", []))


PROTOMAPS_BUILDS_URL = "https://build-metadata.protomaps.dev/builds.json"
PROTOMAPS_BASE_URL = "https://build.protomaps.com/"
PROTOMAPS_TTL_S = 86400


def resolve_pmtiles_url(session, cache_dir: Path) -> tuple[str, float]:
  """Resolve the public Protomaps PMTiles archive URL for mapsd on Asius hardware."""
  direct = os.getenv("MAPSD_PMTILES_URL")
  if direct:
    return direct, time.time() + PROTOMAPS_TTL_S  # noqa: TID251
  saved = cache_dir.parent / "pmtiles-url"
  try:
    response = session.get(PROTOMAPS_BUILDS_URL, timeout=10)
    response.raise_for_status()
    builds = response.json()
    key = builds[-1]["key"] if isinstance(builds, list) and builds else None
    if not isinstance(key, str) or not key.endswith(".pmtiles") or "/" in key:
      raise ValueError("Invalid Protomaps build key")
    url = f"{PROTOMAPS_BASE_URL}{key}"
    write_bytes(saved, url.encode())
    return url, time.time() + PROTOMAPS_TTL_S  # noqa: TID251
  except Exception:
    try:
      url = saved.read_text().strip()
      if url.startswith(PROTOMAPS_BASE_URL):
        return url, time.time() + PROTOMAPS_TTL_S  # noqa: TID251
    except OSError:
      pass
    raise ValueError("Unable to resolve Protomaps archive") from None
