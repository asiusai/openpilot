import asyncio
import json
from typing import cast

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.asius.bitrate import LivestreamBitrateController
from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack, V4L2_BUF_FLAG_KEYFRAME
from openpilot.system.webrtc.helpers import StreamRequestBody
from openpilot.system.webrtc.webrtcd import ServerState, StreamSession, handle_get_stream, on_shutdown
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
    mocker.patch("openpilot.system.webrtc.webrtcd.ASIUS_HARDWARE", True)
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

    mocker.patch("msgq.SubSocket", spec=True, **{"receive.side_effect": [p_frame.to_bytes(), key_frame.to_bytes()]})
    track = LiveStreamVideoStreamTrack("road")
    put = mocker.patch.object(track.params, "put")

    self.loop.run_until_complete(track.recv())
    assert put.call_count == 1
    assert put.call_args.args[:2] == ("LivestreamRequestKeyframe", True)

    track.request_keyframe()
    assert put.call_count == 1
    track.request_keyframe(force=True)
    assert put.call_count == 2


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
