"""webrtcd on Asius: the stock daemon with in-car telemetry, live CAN, hotspot answers, and keyframe-gated video."""
import argparse
import asyncio
import json
import logging
import os
import signal
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from teleoprtc.tracks import TiciVideoStreamTrack

from openpilot.cereal import messaging
from openpilot.common.hardware import ASIUS_HARDWARE
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.system.webrtc.device.bitrate import LivestreamBitrateController
from openpilot.system.webrtc.device.messaging import CerealIncomingMessageProxy, CerealOutgoingMessageProxy
from openpilot.system.webrtc.device.video import EncodedVideoFrame, V4L2_BUF_FLAG_KEYFRAME
from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack as UpstreamLiveStreamVideoStreamTrack
from openpilot.system.webrtc.helpers import WEBRTCD_PORT
from openpilot.system.webrtc.helpers import StreamRequestBody as UpstreamStreamRequestBody
from openpilot.system.webrtc.webrtcd import (SESSION_TIMEOUT_SECONDS, ServerState, WebrtcdHTTPServer, _default_route_ip, _ice_candidates,
                                             _json_response, _shutdown, handle_get_schema, handle_post_notify, on_shutdown, schedule_teardown)
from openpilot.system.webrtc.webrtcd import StreamSession as UpstreamStreamSession
from openpilot.system.webrtc.webrtcd import WebrtcdHandler as UpstreamWebrtcdHandler

__all__ = ["LiveStreamVideoStreamTrack", "ServerState", "StreamRequestBody", "StreamSession", "WebrtcdHandler",
           "handle_get_schema", "handle_get_stream", "handle_post_notify", "on_shutdown", "post_stream_request",
           "touch_webrtcd_demand", "wait_for_webrtcd", "webrtcd_demand_active"]

READ_TIMEOUT_MS = 100  # the reader thread checks for stop, disable, and camera switches this often
KEYFRAME_REQUEST_PERIOD = 0.25  # s
WEBRTCD_DEMAND_PATH = Path(os.environ.get("ASIUS_WEBRTCD_DEMAND_PATH", "/dev/shm/asius_webrtc_demand"))
WEBRTCD_DEMAND_TTL_S = 90.0
WEBRTCD_IDLE_GRACE_S = 45.0

_demand_cache: tuple[Path, int, int, float] | None = None


def touch_webrtcd_demand(ttl_s: float = WEBRTCD_DEMAND_TTL_S, path: Path | None = None) -> None:
  target = WEBRTCD_DEMAND_PATH if path is None else path
  deadline = time.monotonic() + ttl_s
  tmp = target.with_suffix(".tmp")
  try:
    tmp.write_text(f"{deadline:.3f}\n")
    os.replace(tmp, target)
  except OSError:
    pass


def webrtcd_demand_active(path: Path | None = None) -> bool:
  global _demand_cache
  target = WEBRTCD_DEMAND_PATH if path is None else path
  try:
    st = os.stat(target)
  except OSError:
    _demand_cache = None
    return False
  now = time.monotonic()
  if _demand_cache is not None and _demand_cache[:3] == (target, st.st_ino, st.st_mtime_ns):
    return now < _demand_cache[3]
  try:
    deadline = float(target.read_text().strip())
  except (OSError, ValueError):
    _demand_cache = None
    return False
  _demand_cache = (target, st.st_ino, st.st_mtime_ns, deadline)
  return now < deadline


def _close_subscription_socket(sock: messaging.SubSocket | None) -> None:
  if sock is not None:
    # Native msgq SubSockets close on destruction. Some test or alternate sockets expose close().
    close = getattr(sock, "close", None)
    if close is not None:
      close()


@dataclass
class StreamRequestBody(UpstreamStreamRequestBody):
  in_car: bool = False
  local_address: str | None = None  # the device hotspot address: answer there, without external ICE servers


def post_stream_request(body: StreamRequestBody) -> dict:
  t_start = time.monotonic()
  try:
    resp = requests.post(f"http://localhost:{WEBRTCD_PORT}/stream", json=asdict(body), timeout=35)
    resp.raise_for_status()
    ret = resp.json()
    ret["time"] = (time.monotonic() - t_start) * 1000
    return ret
  except requests.Timeout as e:
    raise Exception("device took too long to respond.") from e
  except requests.ConnectionError as e:
    raise Exception("device video service is unavailable.") from e


def wait_for_webrtcd(max_retries: float = 150, poll_interval: float = 0.1) -> None:
  touch_webrtcd_demand()
  attempts = 0
  while attempts < max_retries:
    try:
      if requests.get(f"http://localhost:{WEBRTCD_PORT}/schema", timeout=1).ok:
        return
    except (requests.ConnectionError, requests.Timeout):
      attempts += 1
      time.sleep(poll_interval)
  raise TimeoutError("livestreaming service did not initialize in time.")


class LiveStreamVideoStreamTrack(UpstreamLiveStreamVideoStreamTrack):
  """Sends only from a keyframe on. A reader thread blocks on msgq, so a new frame wakes it at once, without polling.

  msgq wakes a blocked reader with a signal to the thread that made the socket, so the reader thread makes its own socket.
  """
  def __init__(self, camera_type: str, video_enabled: bool = True):
    TiciVideoStreamTrack.__init__(self, camera_type, DT_MDL)  # the stock __init__ makes a socket on this thread
    self._sock = None
    self._sock_lock = threading.Lock()
    self._pts = 0
    self._t0_ns = time.monotonic_ns()
    self.timing_sei_enabled = False
    self.params = Params()
    self._seen_keyframe = False
    self._last_keyframe_request = 0.0
    self.video_enabled = video_enabled

    self._camera = camera_type
    self._generation = 0  # changes on stop, disable, and camera switch: frames read before the change are dropped
    self._stopped = threading.Event()
    self._enabled = threading.Event()
    if video_enabled:
      self._enabled.set()
    self._reader: threading.Thread | None = None
    self._frame = None
    self._frame_ready: asyncio.Event | None = None

  def stop(self) -> None:
    self._generation += 1
    self._stopped.set()
    self._enabled.set()  # wake a disabled reader so that it exits
    with self._sock_lock:
      sock, self._sock = self._sock, None
    _close_subscription_socket(sock)
    super().stop()
    reader = self._reader
    if reader is not None and reader is not threading.current_thread():
      reader.join(timeout=1.0)

  def switch_camera(self, camera_type: str) -> None:
    self._camera = camera_type
    self._generation += 1
    self._frame = None
    self._seen_keyframe = False

  def enable(self, enabled: bool):
    self.video_enabled = enabled
    if enabled:
      self._enabled.set()
    else:
      self._enabled.clear()
      self._generation += 1
      self._frame = None
      self._seen_keyframe = False

  def request_keyframe(self, force: bool = False) -> None:
    now = time.monotonic()
    if not force and now - self._last_keyframe_request < KEYFRAME_REQUEST_PERIOD:
      return
    self._last_keyframe_request = now
    self.params.put("LivestreamRequestKeyframe", True, block=False)

  def _deliver(self, generation: int, msg) -> None:
    if generation != self._generation or self._frame_ready is None:
      return
    self._frame = msg
    self._frame_ready.set()

  def _read_frames(self, loop: asyncio.AbstractEventLoop) -> None:
    sock, camera = None, None
    while not self._stopped.is_set():
      if not self._enabled.wait(READ_TIMEOUT_MS / 1000) or self._stopped.is_set():
        continue
      generation, want = self._generation, self._camera
      try:
        if want != camera:
          old_sock, sock = sock, None
          with self._sock_lock:
            if self._sock is old_sock:
              self._sock = None
          _close_subscription_socket(old_sock)
          old_sock = None
          camera = None
          new_sock = messaging.sub_sock(self.camera_to_sock_mapping[want], conflate=True, timeout=READ_TIMEOUT_MS)
          with self._sock_lock:
            stopped = self._stopped.is_set()
            if not stopped:
              self._sock = new_sock
          if stopped:
            _close_subscription_socket(new_sock)
            return
          sock, camera = new_sock, want
        assert sock is not None
        dat = sock.receive()
        if dat is None:
          continue
        msg = messaging.log_from_bytes(dat)
      except Exception:
        cloudlog.exception("webrtcd.video_read_failed")
        self._stopped.wait(READ_TIMEOUT_MS / 1000)
        continue
      try:
        loop.call_soon_threadsafe(self._deliver, generation, msg)
      except RuntimeError:  # the event loop closed
        return

  def _start_reader(self) -> None:
    if self._reader is None:
      self._frame_ready = asyncio.Event()
      self._reader = threading.Thread(target=self._read_frames, args=(asyncio.get_running_loop(),), name=f"webrtcd-video-{self._camera}",
                                      daemon=True)
      self._reader.start()

  async def recv(self):
    self._start_reader()
    assert self._frame_ready is not None
    while True:
      await self._frame_ready.wait()
      self._frame_ready.clear()
      msg, self._frame = self._frame, None
      if msg is None or not self.video_enabled:
        continue
      if not self._seen_keyframe:
        if not (getattr(msg, msg.which()).idx.flags & V4L2_BUF_FLAG_KEYFRAME):
          self.request_keyframe()
          continue
        self._seen_keyframe = True
      break

    self._pts = ((time.monotonic_ns() - self._t0_ns) * self._clock_rate) // 1_000_000_000
    self.log_debug("track sending frame %d", self._pts)
    return EncodedVideoFrame(self._build_frame_data(msg), self._pts)


class StreamSession(UpstreamStreamSession):
  def __init__(self, body: StreamRequestBody):
    from teleoprtc.builder import WebRTCAnswerBuilder

    self.identifier = str(uuid.uuid4())
    self.params = Params()
    self.is_body = "testJoystick" in body.bridge_services_in

    builder = WebRTCAnswerBuilder(body.sdp, bind_address=body.local_address or _default_route_ip(), local_only=body.local_address is not None)

    self.video_enabled = body.enabled
    # in-car views and live CAN stay open for the whole drive
    self.session_timeout = None if body.in_car or "can" in body.bridge_services_out else SESSION_TIMEOUT_SECONDS
    self.in_car_state = None
    self.in_car_request_id = 0
    self.in_car_request_at = 0.0
    if body.in_car:
      from openpilot.system.webrtc.in_car import InCarTelemetry
      self.in_car_state = InCarTelemetry()
    self.video_tracks: list[LiveStreamVideoStreamTrack] = []
    for camera in body.cameras:
      track = LiveStreamVideoStreamTrack(camera, self.video_enabled)
      self.video_tracks.append(track)
      builder.add_video_stream(camera, track)
    self.stream = builder.stream()
    self.bitrate_controller = None
    if body.cameras:
      if ASIUS_HARDWARE:
        from openpilot.system.asius.bitrate import LivestreamBitrateController as AsiusBitrateController
        self.bitrate_controller = AsiusBitrateController(self.stream.get_receiver_report_stats, self.params, self.video_enabled)
      else:
        self.bitrate_controller = LivestreamBitrateController(self.stream.get_receiver_report_stats, self.params, self.video_enabled)

    self.raw = body.raw
    self.incoming_bridge: CerealIncomingMessageProxy | None = None
    self.incoming_bridge_services = body.bridge_services_in
    self.outgoing_bridge: CerealOutgoingMessageProxy | None = None
    if len(body.bridge_services_in) > 0:
      self.incoming_bridge = CerealIncomingMessageProxy(self.shared_pub_master)
    if len(body.bridge_services_out) > 0:
      if not self.raw and ("can" in body.bridge_services_out or "carParams" in body.bridge_services_out):
        from openpilot.system.webrtc.in_car import AsiusOutgoingMessageProxy
        self.outgoing_bridge = AsiusOutgoingMessageProxy(body.bridge_services_out, self.video_enabled, self.raw)
      else:
        self.outgoing_bridge = CerealOutgoingMessageProxy(body.bridge_services_out, self.video_enabled, self.raw)

    self.run_task: asyncio.Task | None = None
    self.background_tasks: list[asyncio.Task] = []
    self._cleanup_lock = asyncio.Lock()
    self._cleanup_done = False

    self.logger = logging.getLogger("webrtcd")
    cloudlog.warning(
      "New stream session (%s), video cameras %s, video enabled %s, incoming services %s, outgoing services %s, raw %s, in car %s",
      self.identifier, [t.id for t in self.video_tracks], body.enabled, body.bridge_services_in, body.bridge_services_out, body.raw, body.in_car,
    )

  def message_handler(self, message: bytes | str):
    try:
      payload = json.loads(message) if isinstance(message, (bytes, str)) and not (self.raw and isinstance(message, bytes)) else None
      if isinstance(payload, dict):
        match payload.get("type"):
          case "canAck":
            if self.outgoing_bridge is not None:
              from openpilot.system.webrtc.in_car import AsiusOutgoingMessageProxy
              if isinstance(self.outgoing_bridge, AsiusOutgoingMessageProxy):
                self.outgoing_bridge.acknowledge_can(payload.get("sequence"))
            return
          case "inCarState":
            identifier = payload.get("id")
            if (self.in_car_state is not None and type(identifier) is int and self.in_car_request_id < identifier < 2**32
                and time.monotonic() - self.in_car_request_at >= 0.05):
              self.in_car_request_id = identifier
              self.in_car_request_at = time.monotonic()
              self.stream.get_messaging_channel().send(
                json.dumps({"type": "inCarState", "id": identifier, "state": self.in_car_state.snapshot()}, separators=(",", ":")))
            return
          case "livestreamCameraSwitch":
            if len(self.video_tracks) == 1:
              camera = payload["data"]["camera"]
              if camera in self.video_tracks[0].camera_to_sock_mapping:
                self.video_tracks[0].switch_camera(camera)
                self.video_tracks[0].request_keyframe(force=True)
            return
          case "livestreamVideoEnable":
            video_enabled = payload["data"]["enabled"]
            self.video_enabled = video_enabled
            for track in self.video_tracks:
              track.enable(video_enabled)
            if self.outgoing_bridge is not None:
              self.outgoing_bridge.enable(video_enabled)
            if self.bitrate_controller is not None:
              self.bitrate_controller.enable(video_enabled)
            if video_enabled and self.video_tracks:
              self.video_tracks[0].request_keyframe(force=True)
            return
    except Exception:
      self.logger.exception("Cereal incoming proxy failure")
      return
    super().message_handler(message)

  async def run_normal_session(self):
    try:
      await asyncio.wait_for(self.stream.wait_for_disconnection(), timeout=self.session_timeout)
    except TimeoutError:
      self.logger.warning("Stream session (%s) timed out after %s s", self.identifier, self.session_timeout)
      try:
        self.stream.get_messaging_channel().send(json.dumps({"type": "disconnect", "data": "Session timed out"}))
      except Exception:
        pass

  async def run(self):
    try:
      self.stream.set_message_handler(self.message_handler)

      await asyncio.wait_for(self.stream.wait_for_connection(), timeout=15)
      if self.video_enabled and self.video_tracks:
        self.video_tracks[0].request_keyframe(force=True)
      if self.stream.has_messaging_channel():
        if self.incoming_bridge is not None:
          await self.shared_pub_master.add_services_if_needed(self.incoming_bridge_services)
        if self.outgoing_bridge is not None:
          self.outgoing_bridge.add_channel(self.stream.get_messaging_channel())
          self.background_tasks.append(asyncio.create_task(self.outgoing_bridge.run()))
      if self.bitrate_controller is not None:
        self.background_tasks.append(asyncio.create_task(self.bitrate_controller.run()))

      with cloudlog.ctx(session_id=self.identifier):
        cloudlog.warning("webrtcd.session.connected")
      if self.is_body or self.raw:
        await self.run_body_session()
      else:
        await self.run_normal_session()
      with cloudlog.ctx(session_id=self.identifier):
        cloudlog.warning("webrtcd.session.ended")
    except Exception:
      self.logger.exception("Stream session failure")
      with cloudlog.ctx(session_id=self.identifier):
        cloudlog.exception("webrtcd.session.exception")
    finally:
      await self.post_run_cleanup()

  async def post_run_cleanup(self):
    async with self._cleanup_lock:
      if self._cleanup_done:
        return
      self._cleanup_done = True
      if self.video_tracks:
        self.params.put("LivestreamRequestKeyframe", False)
      for task in self.background_tasks:
        task.cancel()
      await asyncio.gather(*self.background_tasks, return_exceptions=True)
      self.background_tasks.clear()
      self.in_car_state = None
      for track in self.video_tracks:
        track.stop()
      self.video_tracks.clear()
      await self.stream.stop()


async def handle_get_stream(state: ServerState, raw_body: bytes, content_type: str) -> tuple[int, bytes, str]:
  if content_type != "application/json":
    return _json_response({"error": "unsupported media type"}, status=415)

  stream_dict = state.streams
  body = StreamRequestBody(**json.loads(raw_body))

  async with state.stream_lock:
    # don't remove existing connection on prewarm request
    enabled = any(s.run_task and not s.run_task.done() and s.video_enabled for s in stream_dict.values())
    if enabled and not body.enabled:
      return _json_response({"error": "busy", "message": "someone else is connected."})

    for sid, s in list(stream_dict.items()):
      if s.run_task and not s.run_task.done():
        try:
          s.stream.get_messaging_channel().send(json.dumps({"type": "disconnect", "data": "Another device has connected, closing this session."}))
        except Exception:
          pass
      await s.stop()
      stream_dict.pop(sid, None)

    # camerad and stream_encoderd run only while a stream with video exists
    touch_webrtcd_demand()
    Params().put_bool("IsLiveStreaming", bool(body.cameras))
    schedule_teardown(state)
    session = StreamSession(body)
    stream_dict[session.identifier] = session
    try:
      answer = await asyncio.wait_for(session.get_answer(), timeout=30)
      cloudlog.event("webrtcd.session.ice_candidates", session_id=session.identifier,
                     offer_candidates=_ice_candidates(body.sdp), answer_candidates=_ice_candidates(answer.sdp))
    except Exception as e:
      await session.stop()
      stream_dict.pop(session.identifier, None)
      schedule_teardown(state)
      logging.getLogger("webrtcd").exception("Failed to create stream answer")
      with cloudlog.ctx(session_id=session.identifier):
        if isinstance(e, TimeoutError):
          cloudlog.warning("webrtcd.session.answer_timeout")
        else:
          cloudlog.exception("webrtcd.session.answer_exception")
      raise
    session.start()

    def remove_finished_session(_: asyncio.Task) -> None:
      stream_dict.pop(session.identifier, None)
      if not stream_dict:
        touch_webrtcd_demand(WEBRTCD_IDLE_GRACE_S)
      schedule_teardown(state)

    assert session.run_task is not None
    session.run_task.add_done_callback(remove_finished_session)

  return _json_response({"sdp": answer.sdp, "type": answer.type})


class WebrtcdHandler(UpstreamWebrtcdHandler):
  def _dispatch_request(self) -> None:
    if urlparse(self.path).path != "/stream" or self.command != "POST":
      super()._dispatch_request()
      return
    assert isinstance(self.server, WebrtcdHTTPServer)
    try:
      result = self._run(handle_get_stream(self.server.state, self._read_body(), self.headers.get_content_type()))
    except Exception as e:
      logging.getLogger("webrtcd").exception("Unhandled error handling %s", self.path)
      result = _json_response({"error": "exception", "message": f"{type(e).__name__}: {e}"}, status=500)
    self._send(*result)


async def _refresh_demand_loop(state: ServerState) -> None:
  while True:
    await asyncio.sleep(15.0)
    if state.streams:
      touch_webrtcd_demand()


def webrtcd_thread(host: str, port: int):
  logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler()])
  from teleoprtc.builder import WebRTCAnswerBuilder
  assert WebRTCAnswerBuilder

  loop = asyncio.new_event_loop()
  asyncio.set_event_loop(loop)
  state = ServerState()
  Params().put_bool("IsLiveStreaming", False)
  loop.call_soon(schedule_teardown, state, 30.0)
  demand_task = loop.create_task(_refresh_demand_loop(state))

  server = WebrtcdHTTPServer((host, port), WebrtcdHandler)
  server.state = state
  server.loop = loop
  threading.Thread(target=server.serve_forever, name="webrtcd-http", daemon=True).start()

  shutdown_tasks: list[asyncio.Task] = []

  def request_shutdown() -> None:
    if not shutdown_tasks:
      demand_task.cancel()
      shutdown_tasks.append(loop.create_task(_shutdown(server, state, loop)))

  for sig in (signal.SIGINT, signal.SIGTERM):
    loop.add_signal_handler(sig, request_shutdown)

  try:
    loop.run_forever()
  finally:
    server.server_close()
    loop.close()


def main():
  parser = argparse.ArgumentParser(description="WebRTC daemon")
  parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to listen on")
  parser.add_argument("--port", type=int, default=WEBRTCD_PORT, help="Port to listen on")
  args = parser.parse_args()
  webrtcd_thread(args.host, args.port)


if __name__ == "__main__":
  main()
