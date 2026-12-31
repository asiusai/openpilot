import asyncio
import base64
import json
import threading
from typing import cast

from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.asius.bitrate import LivestreamBitrateController
from openpilot.system.webrtc.in_car import AsiusOutgoingMessageProxy, FIELDS, InCarTelemetry
from openpilot.system.asius.webrtcd import (
  LiveStreamVideoStreamTrack, ServerState, StreamRequestBody, StreamSession, V4L2_BUF_FLAG_KEYFRAME,
  handle_get_stream, on_shutdown,
)
from teleoprtc.decoder import RtcpReceiverReport


class TestWebrtcV0(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    self.loop = asyncio.new_event_loop()

  def tearDown(self):
    super().tearDown()
    self.loop.close()

  def test_camera_live_answers_with_an_h264_video_track(self):
    offer = "\r\n".join([
      "v=0", "o=- 1 1 IN IP4 0.0.0.0", "s=-", "t=0 0", "a=group:BUNDLE 0 1", "a=msid-semantic:WMS *",
      "m=video 9 UDP/TLS/RTP/SAVPF 97 99", "c=IN IP4 0.0.0.0", "a=recvonly", "a=mid:0", "a=rtcp-mux",
      "a=rtpmap:97 VP8/90000", "a=rtpmap:99 H264/90000", "a=rtcp-fb:99 nack pli",
      "a=fmtp:99 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
      "a=ice-ufrag:abcd", "a=ice-pwd:abcdefghijklmnopqrstuvwx",
      "a=fingerprint:sha-256 15:F3:F0:23:67:44:EE:2C:AA:8C:D9:50:95:26:42:7C:67:EA:1F:D2:92:C5:97:01:7B:2E:57:C9:A3:13:00:4A",
      "a=setup:actpass",
      "m=application 9 UDP/DTLS/SCTP webrtc-datachannel", "c=IN IP4 0.0.0.0", "a=mid:1", "a=sctp-port:5000",
      "a=ice-ufrag:abcd", "a=ice-pwd:abcdefghijklmnopqrstuvwx",
      "a=fingerprint:sha-256 15:F3:F0:23:67:44:EE:2C:AA:8C:D9:50:95:26:42:7C:67:EA:1F:D2:92:C5:97:01:7B:2E:57:C9:A3:13:00:4A",
      "a=setup:actpass", "",
    ])
    body = {"sdp": offer, "cameras": ["road"], "enabled": True, "in_car": True, "local_address": "127.0.0.1"}
    state = ServerState()

    async def run():
      try:
        return await handle_get_stream(state, json.dumps(body).encode(), "application/json")
      finally:
        await on_shutdown(state)

    status, raw, _ = self.loop.run_until_complete(run())
    answer = json.loads(raw)
    assert status == 200 and set(answer) == {"sdp", "type"}
    sections = answer["sdp"].split("\r\nm=")
    video = next(section.splitlines() for section in sections if section.startswith("video "))
    assert [line.split()[1] for line in video if line.startswith("a=rtpmap:")] == ["H264/90000"]
    assert "a=sendonly" in video
    assert any(section.startswith("application ") for section in sections)

  def test_stream_session_enables_bitrate_controller_on_asius_hardware(self, mocker):
    offer = "\r\n".join([
      "v=0", "o=- 1 1 IN IP4 0.0.0.0", "s=-", "t=0 0", "a=group:BUNDLE 0 1", "a=msid-semantic:WMS *",
      "m=video 9 UDP/TLS/RTP/SAVPF 99", "c=IN IP4 0.0.0.0", "a=recvonly", "a=mid:0", "a=rtcp-mux",
      "a=rtpmap:99 H264/90000", "a=rtcp-fb:99 nack pli",
      "a=fmtp:99 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
      "a=ice-ufrag:abcd", "a=ice-pwd:abcdefghijklmnopqrstuvwx",
      "a=fingerprint:sha-256 15:F3:F0:23:67:44:EE:2C:AA:8C:D9:50:95:26:42:7C:67:EA:1F:D2:92:C5:97:01:7B:2E:57:C9:A3:13:00:4A",
      "a=setup:actpass",
      "m=application 9 UDP/DTLS/SCTP webrtc-datachannel", "c=IN IP4 0.0.0.0", "a=mid:1", "a=sctp-port:5000",
      "a=ice-ufrag:abcd", "a=ice-pwd:abcdefghijklmnopqrstuvwx",
      "a=fingerprint:sha-256 15:F3:F0:23:67:44:EE:2C:AA:8C:D9:50:95:26:42:7C:67:EA:1F:D2:92:C5:97:01:7B:2E:57:C9:A3:13:00:4A",
      "a=setup:actpass", "",
    ])
    mocker.patch("openpilot.system.asius.webrtcd.ASIUS_HARDWARE", True)
    real_put = Params.put
    mocker.patch.object(Params, "put", lambda self_p, k, v, block=False: real_put(self_p, k, v, block=True))
    session = StreamSession(StreamRequestBody(sdp=offer, cameras=["road"], enabled=True, local_address="127.0.0.1"))
    try:
      assert isinstance(session.bitrate_controller, LivestreamBitrateController)
      assert session.params.get("LivestreamEncoderBitrate") == 1_500_000
      session.message_handler(json.dumps({"type": "livestreamSettings", "data": {"quality": "low"}}))
      assert session.params.get("LivestreamEncoderBitrate") == 500_000
      session.message_handler(json.dumps({"type": "livestreamSettings", "data": {"quality": "high"}}))
      assert session.params.get("LivestreamEncoderBitrate") == 5_000_000
      session.message_handler(json.dumps({"type": "livestreamSettings", "data": {"quality": "auto"}}))
      assert session.bitrate_controller._auto is True
    finally:
      self.loop.run_until_complete(session.stop())

  def test_livestream_keyframe_requests_on_switch_enable_and_pli(self, mocker):
    p_frame = messaging.new_message("livestreamNarrowRoadEncodeData")
    p_frame.livestreamNarrowRoadEncodeData.idx.flags = 0
    key_frame = messaging.new_message("livestreamNarrowRoadEncodeData")
    key_frame.livestreamNarrowRoadEncodeData.idx.flags = V4L2_BUF_FLAG_KEYFRAME

    track = LiveStreamVideoStreamTrack("road")
    track._reader = threading.current_thread()
    track._frame_ready = asyncio.Event()
    put = mocker.patch.object(track.params, "put")
    self.loop.call_soon(track._deliver, track._generation, messaging.log_from_bytes(p_frame.to_bytes()))
    self.loop.call_later(0.001, track._deliver, track._generation, messaging.log_from_bytes(key_frame.to_bytes()))

    try:
      self.loop.run_until_complete(track.recv())
      assert put.call_count == 1
      assert put.call_args.args[:2] == ("LivestreamRequestKeyframe", True)

      track.request_keyframe()
      assert put.call_count == 1
      track.request_keyframe(force=True)
      assert put.call_count == 2
    finally:
      track.stop()

  def test_livestream_camera_switch_and_stop_close_sockets_and_join_reader(self, mocker):
    class FakeSocket:
      def __init__(self):
        self.closed = threading.Event()

      def receive(self):
        self.closed.wait(0.01)
        return None

      def close(self):
        self.closed.set()

    sockets: list[FakeSocket] = []
    first_socket_created = threading.Event()
    second_socket_created = threading.Event()

    def make_socket(*_args, **_kwargs):
      if sockets:
        assert sockets[0].closed.is_set()
      sock = FakeSocket()
      sockets.append(sock)
      if len(sockets) == 1:
        first_socket_created.set()
      else:
        second_socket_created.set()
      return sock

    mocker.patch("openpilot.system.asius.webrtcd.messaging.sub_sock", side_effect=make_socket)
    track = LiveStreamVideoStreamTrack("road")
    reader = threading.Thread(target=track._read_frames, args=(self.loop,), daemon=True)
    track._reader = reader
    reader.start()

    try:
      assert first_socket_created.wait(1)
      track.switch_camera("wideRoad")
      assert second_socket_created.wait(1)
      assert sockets[0].closed.is_set()
      assert track._sock is sockets[1]

      active_socket = sockets[1]
      track.stop()
      assert active_socket.closed.is_set()
      assert not reader.is_alive()
    finally:
      track.stop()

  def test_in_car_extract_service_matches_to_dict(self):
    samples = [
      ("narrowRoadCameraState", lambda m: setattr(m, "sensor", "os04c10")),
      ("wideRoadCameraState", lambda m: setattr(m, "sensor", "os04c10")),
      ("carState", lambda m: (setattr(m, "vEgo", 12.5), setattr(m, "leftBlinker", True))),
      ("selfdriveState", lambda m: (
        setattr(m, "enabled", True), setattr(m, "state", "enabled"),
        setattr(m, "alertText1", "Pay attention"), setattr(m, "alertText2", "Look ahead"),
        setattr(m, "alertSize", "mid"), setattr(m, "alertStatus", "userPrompt"),
        setattr(m, "alertType", "driverDistracted"), setattr(m, "alertHudVisual", "steerRequired"),
      )),
      ("deviceState", lambda m: (
        setattr(m, "deviceType", "v0"), setattr(m, "started", True),
        setattr(m.usbState, "connected", True), setattr(m, "networkType", "wifi"),
        setattr(m, "thermalStatus", "ok"), setattr(m, "gpuTempC", [42.0]),
        setattr(m, "cpuTempC", [48.5, 49.0]), setattr(m, "freeSpacePercent", 81.25),
      )),
      ("driverMonitoringState", lambda m: (
        setattr(m, "activePolicy", "vision"), setattr(m, "isRHD", True),
        setattr(m, "alertLevel", "one"), setattr(m, "lockout", False),
        setattr(m, "lockoutMinutesRemaining", 0),
        m.init("visionPolicyState"),
        setattr(m.visionPolicyState, "faceDetected", True),
        setattr(m.visionPolicyState, "awarenessPercent", 85),
        setattr(m.visionPolicyState, "isDistracted", False),
        m.visionPolicyState.init("pose"),
        setattr(m.visionPolicyState.pose, "pitch", 0.1),
        setattr(m.visionPolicyState.pose, "yaw", -0.2),
      )),
      ("driverMonitoringState", lambda m: setattr(m, "activePolicy", "wheeltouch")),
      ("extrinsicsCalibration", lambda m: (
        setattr(m, "rpyCalib", [0.01, 0.02, 0.03]),
        setattr(m, "wideFromDeviceEuler", [0.0, 0.01, -0.01]),
        setattr(m, "calStatus", "calibrated"),
        setattr(m, "height", [1.2]),
      )),
    ]
    for name, populate in samples:
      ev = log.Event.new_message()
      ev.init(name)
      populate(getattr(ev, name))
      reader = getattr(ev, name).as_reader()
      expected = {k: v for k, v in reader.to_dict().items() if k in FIELDS[name]}
      if name == "driverMonitoringState" and "visionPolicyState" in expected:
        vision = reader.visionPolicyState
        expected["visionPolicyState"] = {
          "faceDetected": vision.faceDetected,
          "isDistracted": vision.isDistracted,
          "awarenessPercent": vision.awarenessPercent,
          "pose": {"pitch": vision.pose.pitch, "yaw": vision.pose.yaw},
        }
      assert InCarTelemetry._extract_service(name, reader, FIELDS[name]) == expected

    # Unpopulated extrinsicsCalibration returns None (matching required-keys filter).
    ev = log.Event.new_message()
    ev.init("extrinsicsCalibration")
    assert InCarTelemetry._extract_service("extrinsicsCalibration", ev.extrinsicsCalibration.as_reader(), FIELDS["extrinsicsCalibration"]) is None

  def test_model_paths_only_send_xyz_arrays(self):
    ev = log.Event.new_message()
    model = ev.init("modelV2")
    model.position.x = [1.0, 2.0]
    model.position.y = [3.0, 4.0]
    model.position.z = [5.0, 6.0]
    model.laneLineProbs = [0.8]
    model.roadEdgeStds = [0.2]
    lane = model.init("laneLines", 1)[0]
    lane.x, lane.y, lane.z = [1.0], [2.0], [3.0]
    edge = model.init("roadEdges", 1)[0]
    edge.x, edge.y, edge.z = [4.0], [5.0], [6.0]
    reader = model.as_reader()
    result = InCarTelemetry._extract_service("modelV2", reader, FIELDS["modelV2"])
    assert result == {
      "position": {"x": [1.0, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]},
      "laneLines": [{"x": [1.0], "y": [2.0], "z": [3.0]}],
      "laneLineProbs": list(reader.laneLineProbs),
      "roadEdges": [{"x": [4.0], "y": [5.0], "z": [6.0]}],
      "roadEdgeStds": list(reader.roadEdgeStds),
    }

  def test_asius_outgoing_proxy_streams_can_and_car_params_fingerprint(self, mocker):
    can_ev = log.Event.new_message()
    can_ev.logMonoTime = 456
    can_ev.valid = True
    can_list = can_ev.init("can", 1)
    can_list[0].address = 0x123
    can_list[0].src = 1
    can_list[0].dat = b"\x01\x02\x03"

    cp_ev = log.Event.new_message()
    cp_ev.logMonoTime = 789
    cp_ev.valid = True
    cp_ev.init("carParams")
    cp_ev.carParams.carFingerprint = "TOYOTA_COROLLA_TSS2"

    mocker.patch("openpilot.system.webrtc.in_car.messaging.sub_sock", return_value=mocker.Mock())
    mocker.patch("openpilot.system.webrtc.in_car.messaging.recv_one_or_none", side_effect=[can_ev.as_reader(), None])
    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy = AsiusOutgoingMessageProxy(["can", "carParams"])
    mocker.patch.object(messaging.SubMaster, "update", side_effect=lambda _t: proxy.sm.update_msgs(0, [cp_ev]))
    proxy.add_channel(channel)

    proxy.update()
    sent = [json.loads(call.args[0]) for call in channel.send.call_args_list]
    assert sent[0] == {
      "type": "can", "sequence": 1, "logMonoTime": "456", "valid": True, "encoding": "base64",
      "data": [{"address": 0x123, "src": 1, "dat": base64.b64encode(b"\x01\x02\x03").decode("ascii")}],
    }
    assert sent[1] == {"type": "carParams", "logMonoTime": 789, "valid": True, "data": {"carFingerprint": "TOYOTA_COROLLA_TSS2"}}
    proxy.acknowledge_can(1)
    assert proxy.can_pending_bytes == 0


class TestLivestreamBitrateController:
  def _make(self, initial_stats=None):
    stats = dict(initial_stats or {})
    published = []
    now = [0.0]

    class FakeParams:
      def put(self, key, value):
        published.append((key, value))

    ctrl = LivestreamBitrateController(lambda: stats, cast(Params, FakeParams()), enabled=True, clock=lambda: now[0])
    return ctrl, stats, published, now

  def test_starts_medium_ramps_up_and_adapts_down_cleanly(self):
    ctrl, stats, published, now = self._make()
    assert published == [("LivestreamEncoderBitrate", 1_500_000)]

    def step(seq: int, fraction_lost: int, track: str = "road", dt: float = 1.0):
      now[0] += dt
      stats[track] = RtcpReceiverReport(ssrc=1, fraction_lost=fraction_lost, packets_lost=0, highest_seq_no=seq, jitter=0, lsr=seq, dlsr=0)
      loss = ctrl._sample()
      if loss is not None:
        ctrl._update(loss)

    step(1, 0)
    assert ctrl._sample() is None
    assert len(published) == 1

    for burst in range(2, 8):
      step(burst, 0, dt=0.1)
    assert published[-1][1] == 1_500_000

    step(10, 0, dt=1.0)
    step(11, 0, dt=1.0)
    assert published[-1][1] == 3_000_000
    step(12, 0, dt=1.0)
    step(13, 0, dt=1.0)
    step(14, 0, dt=1.0)
    assert published[-1][1] == 5_000_000

    step(15, 13)
    assert published[-1][1] == 5_000_000
    step(16, 13)
    assert published[-1][1] == 3_000_000
    assert ctrl.up_samples == 6

    step(17, 64)
    assert published[-1][1] == 500_000
    assert ctrl.up_samples == 12

    ctrl.level = 2
    step(18, 26)
    assert published[-1][1] == 1_500_000
    assert ctrl.up_samples == 24
    step(19, 26)
    assert published[-1][1] == 500_000
    assert ctrl.up_samples == 24

    for seq in range(20, 20 + 24):
      step(seq, 0)
    assert published[-1][1] == 1_500_000

  def test_counter_resets_across_direction_changes_and_manual_quality(self):
    ctrl, stats, published, now = self._make()

    def step(seq: int, fraction_lost: int):
      now[0] += 1.0
      stats["road"] = RtcpReceiverReport(ssrc=1, fraction_lost=fraction_lost, packets_lost=0, highest_seq_no=seq, jitter=0, lsr=seq, dlsr=0)
      loss = ctrl._sample()
      if loss is not None:
        ctrl._update(loss)

    step(1, 0)
    step(2, 0)
    step(3, 10)
    assert published[-1][1] == 1_500_000
    step(4, 10)
    assert published[-1][1] == 500_000

    ctrl.set_quality("high")
    assert published[-1][1] == 5_000_000
    assert ctrl.level == len(ctrl.bitrates) - 1
    assert ctrl._auto is False
    ctrl.set_quality("med")
    assert published[-1][1] == 1_500_000
    assert ctrl.level == 1
    ctrl.set_quality("auto")
    assert ctrl._auto is True
    assert ctrl.up_samples == ctrl.initial_up_samples
