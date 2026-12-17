"""Device-initiated HTTP proxy through an authorized app.

Any device process can queue an HTTPS request when direct internet is unavailable.
The RAM-backed SQLite database joins callers (such as navd) and appd without a new daemon.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.system.asius.service_hosts import api_origin
from openpilot.system.asius.vamos import device_keys

PROXY_METHODS = {"claimHttpRequest", "sendHttpResponse"}
ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "DELETE"})
REQUEST_SECONDS = 90
CHUNK_BYTES = 3072
MAX_ROUTE_BYTES = 8 * 1024 * 1024
LEASE_SECONDS = 25
MAX_PENDING = 4
# Asius navigation API (api/schema/api.ts): search, places, directions. The API maps the provider response.
REQUEST_PATH = re.compile(r"/(?:search|places/[a-zA-Z0-9._%=-]{1,512}|directions)")
ERRORS = {
  'registration_required': 'Enable Asius services on the device to use navigation.',
  'rate_limited': 'Navigation is busy. Try again shortly.',
  'clock_skew': 'Navigation authentication failed. Check the device clock.',
}


def navigation_authorization(path: str) -> str:
  """`path` is the API path with its query."""
  return device_keys().authorization('GET', api_origin() + path)


def error_code(response) -> str:
  try:
    return str(response.json()['error']['code'])
  except (ValueError, KeyError, TypeError):
    return 'internal'


class NavigationError(ValueError):
  def __init__(self, code: str):
    super().__init__(ERRORS.get(code, 'Navigation service unavailable. Try again shortly.'))
    self.code = code


def _read_limited(response: requests.Response, max_bytes: int, error_cls=ValueError, message: str = "Response is too large") -> bytes:
  if not isinstance(response, requests.Response):
    content = response.content
    if len(content) > max_bytes:
      raise error_cls(message)
    return content
  body = bytearray()
  for chunk in response.iter_content(65536):
    body.extend(chunk)
    if len(body) > max_bytes:
      raise error_cls(message)
  return bytes(body)


class ProxyRequests:
  def __init__(self, params=None, root=None):
    self.params = params if params is not None else Params()
    namespace = hashlib.sha256(self.params.get_param_path().encode()).hexdigest()[:16]
    base = Path(root) if root is not None else (Path(Paths.shm_path()) / f"asius-{os.getuid()}")
    self.path = base / f"asius-proxy-{namespace}.sqlite3"

  @contextmanager
  def database(self):
    self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if self.path.parent.name == f"asius-{os.getuid()}":
      try:
        os.chmod(self.path.parent, 0o700)
      except OSError:
        pass
    db = sqlite3.connect(self.path, timeout=2)
    try:
      os.chmod(self.path, 0o600)
    except OSError:
      pass
    db.row_factory = sqlite3.Row
    try:
      db.execute(
        "CREATE TABLE IF NOT EXISTS requests ("
        + "id TEXT PRIMARY KEY, method TEXT, url TEXT, headers TEXT, body TEXT, sign_api INTEGER, "
        + "destination TEXT, expires REAL, owner TEXT, lease TEXT, lease_until REAL, "
        + "status INTEGER, total INTEGER, digest TEXT, data BLOB, done INTEGER)"
      )
      db.execute("BEGIN IMMEDIATE")
      db.execute("DELETE FROM requests WHERE expires <= ?", (time.monotonic(),))
      yield db
      db.commit()
    except Exception:
      db.rollback()
      raise
    finally:
      db.close()

  def current(self, row) -> bool:
    return row is not None and (row["destination"] is None or json.loads(row["destination"]) == self.params.get("NavDestination"))

  def pending(self) -> list[str]:
    if not self.path.exists():
      return []
    with self.database() as db:
      return [row["id"] for row in db.execute("SELECT * FROM requests WHERE done = 0 AND lease_until < ?", (time.monotonic(),))
              if self.current(row)]

  def request(
    self,
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    *,
    destination=None,
    timeout: float = REQUEST_SECONDS,
    sign_api: bool = False,
  ) -> tuple[int, bytes]:
    if method not in ALLOWED_METHODS:
      raise ValueError(f"Unsupported HTTP method: {method}")
    if not isinstance(url, str) or not url.startswith("https://") or len(url) > 4096:
      raise ValueError("Proxy URL must be https:// and at most 4096 characters")
    encoded_headers = json.dumps(headers) if headers else None
    encoded_body = base64.b64encode(body).decode("ascii") if body is not None else None
    request_id = secrets.token_hex(16)
    with self.database() as db:
      if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] >= MAX_PENDING:
        raise ValueError("Too many proxy requests. Try again.")
      db.execute(
        "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 0, 0, '', ?, 0)",
        (
          request_id, method, url, encoded_headers, encoded_body, int(sign_api),
          json.dumps(destination) if destination is not None else None,
          time.monotonic() + timeout, b"",
        ),
      )
    try:
      while True:
        with self.database() as db:
          row = db.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        if row is None:
          raise ValueError("Cannot reach server. Connect an app with internet access.")
        if not self.current(row):
          raise ValueError("Navigation destination changed")
        if row["done"]:
          decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
          try:
            data = decoder.decompress(row["data"], MAX_ROUTE_BYTES + 1)
          except zlib.error:
            raise ValueError("Invalid compressed proxy response") from None
          if len(data) > MAX_ROUTE_BYTES or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid proxy response")
          return int(row["status"]), data
        time.sleep(0.05)
    finally:
      with self.database() as db:
        db.execute("DELETE FROM requests WHERE id = ?", (request_id,))

  def claim(self, peer: str, requestId: str) -> dict[str, Any]:
    with self.database() as db:
      row = db.execute("SELECT * FROM requests WHERE id = ?", (requestId,)).fetchone()
      if not self.current(row) or row["done"] or row["lease_until"] >= time.monotonic():
        return {"accepted": False}
      lease = secrets.token_hex(16)
      db.execute(
        "UPDATE requests SET owner = ?, lease = ?, lease_until = ?, status = 0, total = 0, digest = '', data = ? WHERE id = ?",
        (peer, lease, time.monotonic() + LEASE_SECONDS, b"", requestId),
      )
      result: dict[str, Any] = {
        "accepted": True,
        "lease": lease,
        "method": row["method"],
        "url": row["url"],
      }
      headers = json.loads(row["headers"]) if row["headers"] else {}
      if row["sign_api"]:
        # Sign at claim time so direct HTTP timeouts cannot expire the app's proof.
        headers["Authorization"] = device_keys().authorization(row["method"], row["url"])
      if headers:
        result["headers"] = headers
      if row["body"] is not None:
        result["body"] = row["body"]
      return result

  def send(
    self,
    peer: str,
    requestId: str,
    lease: str,
    status: int | None = None,
    total: int | None = None,
    digest: str | None = None,
    offset: int | None = None,
    chunk: str | None = None,
    cancel: bool = False,
  ) -> dict[str, Any]:
    if cancel:
      with self.database() as db:
        db.execute(
          "UPDATE requests SET owner = NULL, lease = NULL, lease_until = 0 WHERE id = ? AND owner = ? AND lease = ? AND done = 0",
          (requestId, peer, lease),
        )
      return {"cancelled": True}

    if (
      type(status) is not int or status not in range(200, 600) or
      type(total) is not int or not 1 <= total <= MAX_ROUTE_BYTES or
      type(offset) is not int or offset < 0 or offset % CHUNK_BYTES or
      not isinstance(chunk, str) or len(chunk) > 4096 or
      not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
    ):
      raise ValueError("Invalid proxy response chunk")
    part = base64.b64decode(chunk, validate=True)
    if not 1 <= len(part) <= CHUNK_BYTES or offset + len(part) > total or (offset + len(part) < total and len(part) != CHUNK_BYTES):
      raise ValueError("Invalid proxy response size")
    with self.database() as db:
      row = db.execute("SELECT * FROM requests WHERE id = ?", (requestId,)).fetchone()
      if (not self.current(row) or row["done"] or row["owner"] != peer or row["lease"] != lease or row["lease_until"] < time.monotonic()):
        raise ValueError("Proxy request expired")
      if offset != len(row["data"]) or (offset and (row["status"], row["total"], row["digest"]) != (status, total, digest)):
        raise ValueError("Proxy response changed")
      data = row["data"] + part
      done = len(data) == total
      if done and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Proxy response integrity check failed")
      db.execute(
        "UPDATE requests SET status = ?, total = ?, digest = ?, data = ?, done = ?, lease_until = ? WHERE id = ?",
        (status, total, digest, data, done, time.monotonic() + LEASE_SECONDS, requestId),
      )
      return {"nextOffset": len(data), "done": done}

  def methods(self, peer: str) -> dict[str, Any]:
    return {
      "claimHttpRequest": lambda **kwargs: self.claim(peer, **kwargs),
      "sendHttpResponse": lambda **kwargs: self.send(peer, **kwargs),
    }


def request_json(path, query, *, params=None, destination=None, max_bytes=MAX_ROUTE_BYTES):
  if REQUEST_PATH.fullmatch(path) is None:
    raise ValueError("Unsupported navigation request")
  url = requests.Request('GET', api_origin() + '/v1/nav' + path, params=query).prepare().url
  assert url is not None
  parsed = urlsplit(url)
  forwarded = parsed.path + ('?' + parsed.query if parsed.query else '')
  if len(forwarded) > 4096:
    raise ValueError("Navigation request is too large")
  try:
    response = requests.get(url, headers={"Authorization": navigation_authorization(forwarded)}, timeout=(2, 8),
                            allow_redirects=False, stream=True)
    try:
      if response.status_code != 200:
        raise NavigationError(error_code(response))
      if isinstance(response, requests.Response):
        return json.loads(_read_limited(response, max_bytes))
      _read_limited(response, max_bytes)
      return response.json()
    finally:
      response.close()
  except (requests.ConnectionError, requests.Timeout):
    # An HTTP error proves the server is reachable. Do not retry provider errors through every app.
    status, raw = ProxyRequests(params).request(url, destination=destination, timeout=90 if path == '/directions' else 30, sign_api=True)
    if status != 200:
      raise NavigationError('rate_limited' if status == 429 else 'registration_required' if status == 403 else 'internal') from None
    if len(raw) > max_bytes:
      raise ValueError("Navigation response is too large") from None
    result = json.loads(raw)
    if not isinstance(result, dict):
      raise ValueError("Invalid navigation response") from None
    return result
  except requests.RequestException:
    raise ValueError("Navigation service unavailable. Try again shortly.") from None


class MapboxTiles:
  min_zoom = 0
  max_zoom = 16

  def __init__(self):
    self.cache = OrderedDict()
    self.pending = {}
    self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='mapbox')

  def _fetch(self, key):
    z, x, y = key
    try:
      path = f'/v1/nav/tiles/{z}/{x}/{y}.pbf'
      response = requests.get(api_origin() + path, headers={'Authorization': navigation_authorization(path)}, timeout=10,
                              allow_redirects=False, stream=True)
      try:
        response.raise_for_status()
        return _read_limited(response, 4 * 1024 * 1024, OSError, 'Oversized map tile')
      finally:
        response.close()
    except requests.RequestException:
      # A requests exception can contain the token-bearing URL.
      raise OSError('Unable to fetch Mapbox tiles') from None

  def get(self, z: int, x: int, y: int) -> bytes:
    key = (z, x, y)
    if key in self.cache:
      self.cache.move_to_end(key)
      return self.cache[key]
    future = self.pending.pop(key, None)
    data = future.result() if future else self._fetch(key)
    self.cache[key] = data
    while len(self.cache) > 128:
      self.cache.popitem(last=False)
    return data

  def prefetch(self, tiles):
    # Bound lookahead instead of downloading every tile of a long route.
    # The renderer loads visible tiles on demand. No persistent Mapbox cache.
    return

  def prefetch_view(self, zoom: int, tiles):
    for x, y in tiles:
      key = (zoom, x, y)
      if key not in self.cache and key not in self.pending and len(self.pending) < 16:
        self.pending[key] = self.pool.submit(self._fetch, key)

  def close(self):
    self.pool.shutdown(wait=False, cancel_futures=True)
    self.cache.clear()
    self.pending.clear()
