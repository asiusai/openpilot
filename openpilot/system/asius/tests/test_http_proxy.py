import base64
import gzip
import hashlib
import json
import threading

import pytest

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


@pytest.fixture
def proxy(tmp_path):
  return ProxyRequests(params=FakeParams(str(tmp_path / "params")), root=tmp_path)


@pytest.mark.parametrize("bad_id", [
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
])
def test_claim_rejects_invalid_request_id_before_sqlite(proxy, bad_id):
  with pytest.raises(ValueError, match="request ID"):
    proxy.claim("peer", bad_id)
  assert not proxy.path.exists()

  reply = json.loads(handle(
    {"jsonrpc": "2.0", "id": 1, "method": "claimHttpRequest", "params": {"requestId": bad_id}},
    proxy.methods("peer"),
  ))
  assert "error" in reply
  assert not proxy.path.exists()


@pytest.mark.parametrize("kwargs", [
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
])
def test_send_rejects_invalid_inputs_before_sqlite(proxy, kwargs):
  with pytest.raises(ValueError):
    proxy.send("peer", **kwargs)
  assert not proxy.path.exists()

  reply = json.loads(handle(
    {"jsonrpc": "2.0", "id": 1, "method": "sendHttpResponse", "params": kwargs},
    proxy.methods("peer"),
  ))
  assert "error" in reply
  assert not proxy.path.exists()


def test_claim_cancel_and_send_roundtrip(proxy):
  payload = gzip.compress(b'{"ok":true}')
  digest = hashlib.sha256(payload).hexdigest()
  result: dict = {}

  def worker():
    result["response"] = proxy.request("https://api.asius.ai/v1/nav/search", timeout=5)

  thread = threading.Thread(target=worker)
  thread.start()
  try:
    pending = []
    for _ in range(100):
      pending = proxy.pending()
      if pending:
        break
      threading.Event().wait(0.01)
    assert len(pending) == 1
    req_id = pending[0]

    methods = proxy.methods("peer-a")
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


def test_request_path_allows_long_place_ids():
  # Mapbox address suggestion IDs are longer than 512 characters
  assert REQUEST_PATH.fullmatch("/places/" + "dXJuOm1ieGFkcjo".ljust(2048, "A"))
  assert REQUEST_PATH.fullmatch("/places/" + "A" * 2049) is None
  assert REQUEST_PATH.fullmatch("/places/a/b") is None
