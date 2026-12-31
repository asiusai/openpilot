import base64
import gzip
import hashlib
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from openpilot.system.asius.http_proxy import CHUNK_BYTES, MAX_ROUTE_BYTES, REQUEST_PATH, ProxyRequests
from openpilot.system.athena.rpc import handle

REQ_ID = "a" * 32
LEASE = "b" * 32
DIGEST = "c" * 64


class FakeParams:
  def __init__(self, path: str):
    self._path = path

  def get_param_path(self) -> str:
    return self._path

  def get(self, key: str):
    return None


class TestHttpProxy(unittest.TestCase):
  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    tmp_path = Path(self._tmp.name)
    self.proxy = ProxyRequests(params=FakeParams(str(tmp_path / "params")), root=tmp_path)

  def tearDown(self):
    self._tmp.cleanup()

  def test_claim_rejects_invalid_request_id_before_sqlite(self):
    for bad_id in (
      "",
      "short",
      "a" * 31,
      "a" * 33,
      "A" * 32,
      "g" * 32,
      REQ_ID + "\n",
      123,
      None,
      ["a" * 32],
      {"id": REQ_ID},
    ):
      with self.subTest(bad_id=bad_id):
        with self.assertRaisesRegex(ValueError, "request ID"):
          self.proxy.claim("peer", cast(Any, bad_id))
        assert not self.proxy.path.exists()

        reply = json.loads(handle(
          {"jsonrpc": "2.0", "id": 1, "method": "claimHttpRequest", "params": {"requestId": bad_id}},
          self.proxy.methods("peer"),
        ))
        assert "error" in reply
        assert not self.proxy.path.exists()

  def test_send_rejects_invalid_inputs_before_sqlite(self):
    for kwargs in (
      {"requestId": "A" * 32, "lease": LEASE, "cancel": True},
      {"requestId": {"bad": 1}, "lease": LEASE, "cancel": True},
      {"requestId": REQ_ID, "lease": "short", "cancel": True},
      {"requestId": REQ_ID, "lease": [LEASE], "cancel": True},
      {"requestId": REQ_ID, "lease": LEASE, "cancel": "yes"},
      {"requestId": REQ_ID, "lease": LEASE, "cancel": 1},
      {"requestId": REQ_ID, "lease": LEASE, "cancel": None},
      {"requestId": REQ_ID, "lease": LEASE, "cancel": True, "status": 200},
      {"requestId": REQ_ID, "lease": LEASE, "status": True, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 199, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 600, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 0, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": MAX_ROUTE_BYTES + 1, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": True, "digest": DIGEST, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": "C" * 64, "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST + "\n", "offset": 0, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": -1, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": False, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": CHUNK_BYTES + 1, "digest": DIGEST, "offset": 1, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": CHUNK_BYTES, "chunk": "YQ=="},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": 0, "chunk": 123},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "A" * 4097},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "!!!not-base64!!!"},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": 0, "chunk": "é"},
      {"requestId": REQ_ID, "lease": LEASE, "status": 200, "total": 1, "digest": DIGEST, "offset": 0, "chunk": ""},
    ):
      with self.subTest(kwargs=kwargs):
        with self.assertRaises(ValueError):
          self.proxy.send("peer", **cast(dict[str, Any], kwargs))
        assert not self.proxy.path.exists()

        reply = json.loads(handle(
          {"jsonrpc": "2.0", "id": 1, "method": "sendHttpResponse", "params": kwargs},
          self.proxy.methods("peer"),
        ))
        assert "error" in reply
        assert not self.proxy.path.exists()

  def test_claim_cancel_and_send_roundtrip(self):
    payload = gzip.compress(b'{"ok":true}')
    digest = hashlib.sha256(payload).hexdigest()
    result: dict = {}

    def worker():
      result["response"] = self.proxy.request("https://api.asius.ai/v1/nav/search", timeout=5)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
      pending = []
      for _ in range(100):
        pending = self.proxy.pending()
        if pending:
          break
        threading.Event().wait(0.01)
      assert len(pending) == 1
      req_id = pending[0]

      methods = self.proxy.methods("peer-a")
      claimed = methods["claimHttpRequest"](requestId=req_id)
      assert claimed["accepted"] is True
      lease = claimed["lease"]

      assert methods["sendHttpResponse"](requestId=req_id, lease=lease, cancel=True) == {"cancelled": True}

      reclaimed = methods["claimHttpRequest"](requestId=req_id)
      assert reclaimed["accepted"] is True
      reply = methods["sendHttpResponse"](
        requestId=req_id,
        lease=reclaimed["lease"],
        status=200,
        total=len(payload),
        digest=digest,
        offset=0,
        chunk=base64.b64encode(payload).decode("ascii"),
      )
      assert reply == {"nextOffset": len(payload), "done": True}
    finally:
      thread.join(timeout=5)
    assert result["response"] == (200, b'{"ok":true}')

  def test_unclaimed_request_expires_with_timeout_error(self):
    with self.assertRaisesRegex(TimeoutError, "timed out"):
      self.proxy.request("https://api.asius.ai/v1/nav/search", timeout=0)
    with self.proxy.database() as db:
      assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0

  def test_request_path_allows_long_place_ids(self):
    # Mapbox address suggestion IDs are longer than 512 characters
    assert REQUEST_PATH.fullmatch("/places/" + "dXJuOm1ieGFkcjo".ljust(2048, "A"))
    assert REQUEST_PATH.fullmatch("/places/" + "A" * 2049) is None
    assert REQUEST_PATH.fullmatch("/places/a/b") is None

  def test_pending_empty_cache_skips_sqlite_and_invalidates_on_write(self):
    # Create an empty DB via database(), simulating post-request steady state.
    with self.proxy.database():
      pass
    assert self.proxy.pending() == []
    with patch.object(sqlite3, "connect", side_effect=AssertionError("should not open sqlite when unchanged")):
      assert self.proxy.pending() == []

    # An external writer inserting a request increments the SQLite change counter and invalidates the cache immediately.
    writer = ProxyRequests(params=self.proxy.params, root=self.proxy.path.parent)
    with writer.database() as db:
      db.execute(
        "INSERT INTO requests VALUES (?, 'GET', 'https://api.asius.ai/v1/nav/search', NULL, NULL, 0, NULL, ?, NULL, NULL, 0, 0, 0, '', ?, 0)",
        (REQ_ID, time.monotonic() + 30, b""),
      )
    assert self.proxy.pending() == [REQ_ID]

    # Active lease must not cache empty so expiry wakes pending() without another DB write.
    claimed = self.proxy.claim("peer-a", REQ_ID)
    assert claimed["accepted"] is True
    assert self.proxy.pending() == []
    assert self.proxy._empty_token is None
