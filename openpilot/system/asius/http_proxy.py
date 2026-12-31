"""Device-initiated HTTP proxy through an authorized app.

Any device process can queue an HTTPS request when direct internet is unavailable.
The RAM-backed SQLite database joins callers (such as navd) and appd without a new daemon.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.system.asius.service_hosts import api_origin
from openpilot.system.asius.vamos import device_keys

ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "DELETE"})
REQUEST_SECONDS = 90
CHUNK_BYTES = 3072
MAX_ROUTE_BYTES = 8 * 1024 * 1024
LEASE_SECONDS = 25
MAX_PENDING = 4
# Asius navigation API (api/schema/api.ts): search, places, directions. The API maps the provider response.
# Mapbox address IDs are longer than 512 characters. navigation.py and the API allow 2048.
REQUEST_PATH = re.compile(r"/(?:search|places/[a-zA-Z0-9._%=-]{1,2048}|directions)")
HEX32 = re.compile(r"[a-f0-9]{32}", re.ASCII)
HEX64 = re.compile(r"[a-f0-9]{64}", re.ASCII)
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
    self._empty_token: tuple[int, int, int, bytes] | None = None
    self._db_missing = False

  def _part_path(self, request_id: str) -> Path:
    return self.path.parent / f"{request_id}.part"

  def _db_token(self) -> tuple[int, int, int, bytes] | None:
    try:
      st = os.stat(self.path)
    except FileNotFoundError:
      self._empty_token = None
      self._db_missing = True
      return None
    except OSError:
      self._db_missing = False
      return None
    self._db_missing = False
    stat_token = (st.st_ino, st.st_size, st.st_mtime_ns)
    if self._empty_token is not None and self._empty_token[:3] == stat_token:
      return self._empty_token
    try:
      fd = os.open(self.path, os.O_RDONLY)
    except OSError:
      return None
    try:
      st = os.fstat(fd)
      header = os.pread(fd, 28, 0)
    except OSError:
      return None
    finally:
      os.close(fd)
    # Only cache rollback-journal SQLite files (format version 1/1), where bytes 24..28 increment on every commit.
    if len(header) < 28 or header[18] != 1 or header[19] != 1:
      return None
    return (st.st_ino, st.st_size, st.st_mtime_ns, header[24:28])

  @contextmanager
  def database(self):
    self._empty_token = None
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
    token = self._db_token()
    if token is not None and token == self._empty_token:
      return []
    if self._db_missing:
      return []
    now = time.monotonic()
    try:
      db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
      db.row_factory = sqlite3.Row
      try:
        rows = db.execute(
          "SELECT id, destination, lease_until FROM requests WHERE done = 0 AND expires > ?",
          (now,),
        ).fetchall()
      finally:
        db.close()
    except sqlite3.OperationalError:
      self._empty_token = None
      return []
    if not rows:
      # Safe to skip future SQLite opens until the file changes only when zero unexpired undone rows exist.
      self._empty_token = token
      return []
    self._empty_token = None
    return [row["id"] for row in rows if row["lease_until"] < now and self.current(row)]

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
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
      raise ValueError("Invalid proxy timeout")
    if not isinstance(url, str) or not url.startswith("https://") or len(url) > 4096:
      raise ValueError("Proxy URL must be https:// and at most 4096 characters")
    encoded_headers = json.dumps(headers) if headers else None
    encoded_body = base64.b64encode(body).decode("ascii") if body is not None else None
    request_id = secrets.token_hex(16)
    expires = time.monotonic() + timeout
    with self.database() as db:
      if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] >= MAX_PENDING:
        raise ValueError("Too many proxy requests. Try again.")
      db.execute(
        "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 0, 0, '', ?, 0)",
        (
          request_id, method, url, encoded_headers, encoded_body, int(sign_api),
          json.dumps(destination) if destination is not None else None,
          expires, b"",
        ),
      )
    try:
      while True:
        if time.monotonic() >= expires:
          with self.database() as db:
            db.execute("DELETE FROM requests WHERE id = ?", (request_id,))
          raise TimeoutError("Proxy request timed out")
        with self.database() as db:
          row = db.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        if row is None:
          if time.monotonic() >= expires:
            raise TimeoutError("Proxy request timed out")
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
      self._part_path(request_id).unlink(missing_ok=True)

  def claim(self, peer: str, requestId: str) -> dict[str, Any]:
    if not isinstance(peer, str):
      raise ValueError("Invalid proxy peer")
    if not isinstance(requestId, str) or HEX32.fullmatch(requestId) is None:
      raise ValueError("Invalid proxy request ID")
    with self.database() as db:
      row = db.execute("SELECT * FROM requests WHERE id = ?", (requestId,)).fetchone()
      if not self.current(row) or row["done"] or row["lease_until"] >= time.monotonic():
        return {"accepted": False}
      lease = secrets.token_hex(16)
      with self._part_path(requestId).open("wb"):
        pass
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
    if not isinstance(peer, str):
      raise ValueError("Invalid proxy peer")
    if not isinstance(requestId, str) or HEX32.fullmatch(requestId) is None:
      raise ValueError("Invalid proxy request ID")
    if not isinstance(lease, str) or HEX32.fullmatch(lease) is None:
      raise ValueError("Invalid proxy lease")
    if type(cancel) is not bool:
      raise ValueError("Invalid proxy cancel flag")
    if cancel:
      if any(v is not None for v in (status, total, digest, offset, chunk)):
        raise ValueError("Invalid proxy cancel request")
      with self.database() as db:
        db.execute(
          "UPDATE requests SET owner = NULL, lease = NULL, lease_until = 0 WHERE id = ? AND owner = ? AND lease = ? AND done = 0",
          (requestId, peer, lease),
        )
      return {"cancelled": True}

    if (
      type(status) is not int or status not in range(200, 600) or
      type(total) is not int or not 1 <= total <= MAX_ROUTE_BYTES or
      type(offset) is not int or not 0 <= offset < total or offset % CHUNK_BYTES or
      not isinstance(chunk, str) or len(chunk) > 4096 or
      not isinstance(digest, str) or HEX64.fullmatch(digest) is None
    ):
      raise ValueError("Invalid proxy response chunk")
    try:
      part = base64.b64decode(chunk, validate=True)
    except ValueError:
      raise ValueError("Invalid proxy response chunk") from None
    if not 1 <= len(part) <= CHUNK_BYTES or offset + len(part) > total or (offset + len(part) < total and len(part) != CHUNK_BYTES):
      raise ValueError("Invalid proxy response size")
    with self.database() as db:
      row = db.execute("SELECT * FROM requests WHERE id = ?", (requestId,)).fetchone()
      if (not self.current(row) or row["done"] or row["owner"] != peer or row["lease"] != lease or row["lease_until"] < time.monotonic()):
        raise ValueError("Proxy request expired")
      part_path = self._part_path(requestId)
      try:
        current_size = part_path.stat().st_size
      except OSError:
        raise ValueError("Proxy request expired") from None
      if offset != current_size or (offset and (row["status"], row["total"], row["digest"]) != (status, total, digest)):
        raise ValueError("Proxy response changed")
      try:
        with part_path.open("r+b") as output:
          if output.seek(0, os.SEEK_END) != offset:
            raise ValueError("Proxy response changed")
          output.write(part)
          output.flush()
          total_received = output.tell()
          done = total_received == total
          data = b""
          if done:
            output.seek(0)
            if hashlib.file_digest(output, "sha256").hexdigest() != digest:
              output.truncate(offset)
              raise ValueError("Proxy response integrity check failed")
            output.seek(0)
            data = output.read()
      except OSError:
        raise ValueError("Proxy request expired") from None
      db.execute(
        "UPDATE requests SET status = ?, total = ?, digest = ?, data = ?, done = ?, lease_until = ? WHERE id = ?",
        (status, total, digest, data, done, time.monotonic() + LEASE_SECONDS, requestId),
      )
      return {"nextOffset": total_received, "done": done}

  def methods(self, peer: str) -> dict[str, Any]:
    def claimHttpRequest(requestId: str) -> dict[str, Any]:
      return self.claim(peer, requestId)

    def sendHttpResponse(
      requestId: str,
      lease: str,
      status: int | None = None,
      total: int | None = None,
      digest: str | None = None,
      offset: int | None = None,
      chunk: str | None = None,
      cancel: bool = False,
    ) -> dict[str, Any]:
      return self.send(peer, requestId, lease, status=status, total=total, digest=digest, offset=offset, chunk=chunk, cancel=cancel)

    return {
      "claimHttpRequest": claimHttpRequest,
      "sendHttpResponse": sendHttpResponse,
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
