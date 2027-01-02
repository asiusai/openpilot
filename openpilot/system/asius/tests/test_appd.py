import json
import os
import socket
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.system.asius import appd, methods, procs
from openpilot.system.asius.registration import UNREGISTERED_DONGLE_ID


class FakeSocket:
  def __init__(self, incoming: bytes):
    self.incoming = incoming
    self.sent: list[bytes] = []
    self.closed = False

  def recv(self, _size: int) -> bytes:
    data, self.incoming = self.incoming, b""
    return data

  def sendall(self, data: bytes) -> None:
    self.sent.append(data)

  def close(self) -> None:
    self.closed = True


class TestAppd(unittest.TestCase):
  def test_saturated_rpc_pool_returns_busy_without_submission(self):
    sock = FakeSocket(b'{"type":"call","id":9,"method":"getParams"}\n')
    connection = appd.AgentConnection(cast(socket.socket, sock))
    with patch.object(appd, "_in_flight_calls", appd.threading.BoundedSemaphore(0)):
      with ThreadPoolExecutor(max_workers=1) as pool:
        appd.serve_calls(connection, pool)
      response = json.loads(sock.sent[0])

    self.assertEqual(response["id"], 9)
    self.assertEqual(response["error"]["code"], appd.RPC_BUSY)
    self.assertRegex(response["error"]["message"].lower(), "busy")

  def test_offroad_state_skips_unchanged_and_pushes_on_change_or_heartbeat(self):
    samples = [
      (1.0, {"sampledAt": 1.0, "services": {"deviceState": {"started": False, "uptime": 100, "memoryUsagePercent": 30}}}),
      (2.0, {"sampledAt": 2.0, "services": {"deviceState": {"started": False, "uptime": 101, "memoryUsagePercent": 30}}}),
      (3.0, {"sampledAt": 3.0, "services": {"deviceState": {"started": False, "uptime": 102, "memoryUsagePercent": 35}}}),
      (4.0, {"sampledAt": 4.0, "services": {"deviceState": {"started": False, "uptime": 103, "memoryUsagePercent": 35}}}),
      (13.5, {"sampledAt": 13.5, "services": {"deviceState": {"started": False, "uptime": 113, "memoryUsagePercent": 35}}}),
    ]
    step = [0]

    class FakeSampler:
      def __init__(self, _sm, _params):
        self.is_live_streaming = False

      def sample(self):
        return samples[step[0]][1]

    class FakeSM:
      alive = {"deviceState": True, "driverMonitoringState": False, "selfdriveState": False, "pandaStates": False}

      def __getitem__(self, key):
        return SimpleNamespace(started=False)

    sock = FakeSocket(b"")

    class FakeConnection(appd.AgentConnection):
      def __init__(self, s):
        super().__init__(s)
        orig_event = self.closed

        class StepEvent:
          def is_set(self):
            return orig_event.is_set()

          def set(self):
            orig_event.set()

          def wait(self, _timeout=None):
            step[0] += 1
            if step[0] >= len(samples):
              orig_event.set()
            return orig_event.is_set()

        self.closed = cast(Any, StepEvent())

    with patch.object(appd, "AgentConnection", FakeConnection), \
         patch.object(appd.methods, "LiveStateSampler", FakeSampler), \
         patch.object(appd, "serve_calls", lambda *a, **kw: None), \
         patch.object(appd.time, "monotonic", side_effect=lambda: samples[min(step[0], len(samples) - 1)][0]):
      with ThreadPoolExecutor(max_workers=1) as pool:
        appd.run_connection(cast(socket.socket, sock), cast(Any, FakeSM()), cast(Any, None), pool)

    sent_states = [json.loads(raw)["state"] for raw in sock.sent if json.loads(raw).get("type") == "state"]
    # Sent on initial (t=1.0), real change (t=3.0), and 10s heartbeat (t=13.5); skipped at t=2.0 and t=4.0.
    self.assertEqual([s["sampledAt"] for s in sent_states], [1.0, 3.0, 13.5])

  def test_live_state_sampler_skips_30s_reload_when_params_unchanged(self):
    with tempfile.TemporaryDirectory() as tmp:
      params = MagicMock()
      params.get_param_path.return_value = tmp
      params.get_bool.return_value = False
      sm = MagicMock()
      sm.alive = dict.fromkeys(methods.LIVE_STATE_SERVICES, False)
      sm.valid = dict.fromkeys(methods.LIVE_STATE_SERVICES, False)
      sm.recv_frame = dict.fromkeys(methods.LIVE_STATE_SERVICES, 0)
      sm.logMonoTime = dict.fromkeys(methods.LIVE_STATE_SERVICES, 0)

      sampler = methods.LiveStateSampler(sm, params)
      now = [100.0]
      with patch.object(methods.time, "monotonic", side_effect=lambda: now[0]), \
           patch.object(methods, "_live_state_snapshot", return_value={"params": {}}) as snap, \
           patch.object(sampler._route_store, "state", return_value={}), \
           patch.object(sampler._proxy_requests, "pending", return_value=[]):
        sampler.sample()
        self.assertEqual(snap.call_count, 1)

        # Even 60s later with unchanged params dir, snapshot must NOT reload.
        now[0] = 160.0
        sampler.sample()
        self.assertEqual(snap.call_count, 1)

        # Param change within < 1s must not be dropped once 1s elapses.
        (Path(tmp) / "marker").write_text("1")
        st1 = os.stat(tmp)
        os.utime(tmp, ns=(st1.st_atime_ns, st1.st_mtime_ns + 1_000_000))
        now[0] = 160.2
        sampler.sample()
        # updated_at was 100.0, so >= 1s already elapsed; reloads immediately.
        self.assertEqual(snap.call_count, 2)

        (Path(tmp) / "marker2").write_text("2")
        st2 = os.stat(tmp)
        os.utime(tmp, ns=(st2.st_atime_ns, st2.st_mtime_ns + 2_000_000))
        now[0] = 160.4
        sampler.sample()
        self.assertEqual(snap.call_count, 2)  # throttled (< 1s since 160.2)

        now[0] = 161.3
        sampler.sample()
        self.assertEqual(snap.call_count, 3)  # deferred reload fires without losing change

  def test_procs_registration_gating_and_param_cache(self):
    with OpenpilotPrefix():
      params = Params()
      cp = cast(Any, SimpleNamespace(notCar=False))
      procs._param_cache_dir_key = None
      procs._ublox_set = None

      self.assertFalse(procs.registered(False, params, cp))
      params.put("DongleId", UNREGISTERED_DONGLE_ID, block=True)
      self.assertFalse(procs.registered(False, params, cp))
      params.put("DongleId", "1234567890abcdef", block=True)
      self.assertTrue(procs.registered(False, params, cp))

      params.put_bool("StorageUploadEnabled", True, block=True)
      with patch.object(procs, "PC", False):
        self.assertTrue(procs.storage_upload(False, params, cp))
      params.put("DongleId", UNREGISTERED_DONGLE_ID, block=True)
      with patch.object(procs, "PC", False):
        self.assertFalse(procs.storage_upload(False, params, cp))

      # m10d sets UbloxAvailable once per params dir and avoids redundant writes.
      with patch.object(params, "put_bool", wraps=params.put_bool) as put_bool:
        self.assertTrue(procs.m10d(True, params, cp))
        self.assertTrue(procs.m10d(True, params, cp))
        self.assertEqual(put_bool.call_count, 1)
      self.assertTrue(params.get_bool("UbloxAvailable"))

  def test_webrtcd_on_demand_ttl_lifecycle(self):
    from openpilot.system.asius import webrtcd
    with tempfile.TemporaryDirectory() as tmp:
      demand = Path(tmp) / "webrtc_demand"
      webrtcd._demand_cache = None
      self.assertFalse(webrtcd.webrtcd_demand_active(demand))
      now = [100.0]
      with patch.object(webrtcd.time, "monotonic", side_effect=lambda: now[0]):
        webrtcd.touch_webrtcd_demand(ttl_s=30.0, path=demand)
        self.assertTrue(webrtcd.webrtcd_demand_active(demand))
        now[0] = 129.0
        self.assertTrue(webrtcd.webrtcd_demand_active(demand))
        now[0] = 131.0
        self.assertFalse(webrtcd.webrtcd_demand_active(demand))
      webrtcd._demand_cache = None


if __name__ == "__main__":
  unittest.main()
