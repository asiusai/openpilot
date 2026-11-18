import asyncio
import base64
import json
import time

import fastcapnp as capnp
from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import messaging, log
from teleoprtc.tracks import VIDEO_CLOCK_RATE

from openpilot.system.webrtc.device.messaging import CerealOutgoingMessageProxy, CerealIncomingMessageProxy
from openpilot.system.webrtc.helpers import StreamRequestBody
from openpilot.system.webrtc.webrtcd import ServerState, StreamSession, handle_get_stream
from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack, V4L2_BUF_FLAG_KEYFRAME


class TestStreamSession(OpenpilotTestCase):
  def setup_method(self):
    self.loop = asyncio.new_event_loop()

  def teardown_method(self):
    self.loop.stop()
    self.loop.close()

  def test_dragon_leaves_the_live_encoder_bitrate_at_startup_value(self, mocker):
    mocker.patch('teleoprtc.builder.WebRTCAnswerBuilder')
    mocker.patch('openpilot.system.webrtc.device.video.LiveStreamVideoStreamTrack')
    mocker.patch('openpilot.system.webrtc.webrtcd._default_route_ip', return_value=None)
    params = mocker.patch('openpilot.system.webrtc.webrtcd.Params').return_value
    mocker.patch('openpilot.system.webrtc.webrtcd.ASIUS_HARDWARE', True)
    dragon = StreamSession(StreamRequestBody('offer', ['road'], True))
    assert dragon.bitrate_controller is None
    params.put.assert_not_called()
    mocker.patch('openpilot.system.webrtc.webrtcd.ASIUS_HARDWARE', False)
    other = StreamSession(StreamRequestBody('offer', ['road'], True))
    assert other.bitrate_controller is not None
    params.put.assert_called_once()

  def test_outgoing_proxy(self, mocker):
    test_msg = log.Event.new_message()
    test_msg.logMonoTime = 123
    test_msg.valid = True
    test_msg.customReservedRawData0 = b"test"
    expected_dict = {"type": "customReservedRawData0", "logMonoTime": 123, "valid": True, "data": "test"}
    expected_json = json.dumps(expected_dict).encode()

    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy = CerealOutgoingMessageProxy(["customReservedRawData0"])
    def mocked_update(t):
      proxy.sm.update_msgs(0, [test_msg])

    mocker.patch.object(messaging.SubMaster, "update", side_effect=mocked_update)
    proxy.add_channel(channel)

    proxy.update()

    channel.send.assert_called_once_with(expected_json)

  def test_outgoing_proxy_raw(self, mocker):
    pm = messaging.PubMaster(["customReservedRawData0"])
    proxy = CerealOutgoingMessageProxy(["customReservedRawData0"], raw=True)
    channel = mocker.Mock()
    channel.is_open.return_value = True
    channel.max_message_size.return_value = 1024
    proxy.add_channel(channel)

    small = messaging.new_message(None, customReservedRawData0=b"test").to_bytes()
    big = messaging.new_message(None, customReservedRawData0=bytes(2048)).to_bytes()
    pm.send("customReservedRawData0", small)
    pm.send("customReservedRawData0", big)
    proxy.update()

    # raw capnp bytes are passed through, messages bigger than the channel's max are dropped
    channel.send.assert_called_once_with(small)

  def test_can_proxy_preserves_packets_and_binary_data(self, mocker):
    packets = []
    for index in range(3):
      packet = messaging.new_message("can", 1)
      packet.logMonoTime = 10000000000000000 + index
      packet.valid = True
      packet.can[0].address = 0x1fffffff
      packet.can[0].src = 2
      packet.can[0].dat = bytes([0, 128, 255, index])
      packets.append(packet)
    socket = mocker.patch.object(messaging, "sub_sock", return_value=object())
    receive = mocker.patch.object(messaging, "recv_one_or_none", side_effect=[*packets, None])
    proxy = CerealOutgoingMessageProxy(["can"])
    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy.add_channel(channel)
    proxy.update()
    socket.assert_called_once_with("can", conflate=False, timeout=0)
    assert receive.call_count == 4
    assert "can" not in proxy.sm.services
    assert channel.send.call_count == 3
    for index, call in enumerate(channel.send.call_args_list):
      received = json.loads(call.args[0])
      assert received["sequence"] == index + 1
      assert received["logMonoTime"] == str(packets[index].logMonoTime)
      assert received["encoding"] == "base64"
      assert base64.b64decode(received["data"][0]["dat"]) == bytes([0, 128, 255, index])

  def test_car_params_sends_fingerprint_without_binary_firmware_or_vin(self, mocker):
    packet = messaging.new_message("carParams")
    packet.valid = True
    packet.carParams.carFingerprint = "TESLA_MODEL_3"
    packet.carParams.carVin = "private"
    packet.carParams.init("carFw", 1)[0].fwVersion = bytes([0, 128, 255])
    proxy = CerealOutgoingMessageProxy(["carParams"])
    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy.add_channel(channel)
    mocker.patch.object(messaging.SubMaster, "update", side_effect=lambda _: proxy.sm.update_msgs(0, [packet]))
    proxy.update()
    received = json.loads(channel.send.call_args.args[0])
    assert received["type"] == "carParams"
    assert received["valid"]
    assert received["data"] == {"carFingerprint": "TESLA_MODEL_3"}

  def test_can_ack_releases_only_received_packets(self, mocker):
    mocker.patch.object(messaging, "sub_sock", return_value=object())
    proxy = CerealOutgoingMessageProxy(["can"])
    proxy.can_sequence = 3
    proxy.can_pending.extend([(1, 100), (2, 150), (3, 200)])
    proxy.can_pending_bytes = 450
    proxy.acknowledge_can(4)
    proxy.acknowledge_can(True)
    assert proxy.can_pending_bytes == 450
    proxy.acknowledge_can(2)
    assert proxy.can_pending_bytes == 200
    assert list(proxy.can_pending) == [(3, 200)]
    proxy.acknowledge_can(1)
    assert proxy.can_pending_bytes == 200
    proxy.acknowledge_can(3)
    assert proxy.can_pending_bytes == 0

  def test_can_proxy_closes_slow_receiver(self, mocker):
    mocker.patch.object(messaging, "sub_sock", return_value=object())
    receive = mocker.patch.object(messaging, "recv_one_or_none")
    proxy = CerealOutgoingMessageProxy(["can"])
    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy.can_pending_bytes = 1024 * 1024 + 1
    proxy.add_channel(channel)
    proxy.update()
    channel.close.assert_called_once()
    receive.assert_not_called()
    assert not proxy._enabled

  def test_incoming_proxy(self, mocker):
    tested_msgs = [
      {"type": "customReservedRawData0", "data": "test"}, # primitive
      {"type": "can", "data": [{"address": 0, "dat": "", "src": 0}]}, # list
      {"type": "testJoystick", "data": {"axes": [0, 0], "buttons": [False]}}, # dict
    ]

    mocked_pubmaster = mocker.MagicMock(spec=messaging.PubMaster)

    proxy = CerealIncomingMessageProxy(mocked_pubmaster)

    for msg in tested_msgs:
      proxy.send(json.dumps(msg).encode())

      mocked_pubmaster.send.assert_called_once()
      mt, md = mocked_pubmaster.send.call_args.args
      msg_type = msg["type"]
      assert isinstance(msg_type, str)
      assert mt == msg_type
      assert isinstance(md, capnp._DynamicStructBuilder)
      assert hasattr(md, msg_type)

      mocked_pubmaster.reset_mock()

  def test_livestream_track(self, mocker):
    fake_msg = messaging.new_message("livestreamCabinEncodeData")
    fake_msg.livestreamCabinEncodeData.idx.flags = V4L2_BUF_FLAG_KEYFRAME

    config = {"receive.return_value": fake_msg.to_bytes()}
    mocker.patch("msgq.SubSocket", spec=True, **config)
    track = LiveStreamVideoStreamTrack("driver")

    assert track.id.startswith("driver")

    for i in range(5):
      packet = self.loop.run_until_complete(track.recv())
      if i == 0:
        start_ns = time.monotonic_ns()
        start_pts = packet.pts
      assert abs(i + packet.pts - (start_pts + (((time.monotonic_ns() - start_ns) * VIDEO_CLOCK_RATE) // 1_000_000_000))) < 450 #5ms
      assert bytes(packet) == b""

  def test_stream_rejects_non_json_content_type(self):
    response = self.loop.run_until_complete(handle_get_stream(ServerState(), b"{}", "text/plain"))

    assert response == (415, b'{"error": "unsupported media type"}', "application/json; charset=utf-8")
