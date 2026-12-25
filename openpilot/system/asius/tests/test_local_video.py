import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openpilot.system.asius import local_video
from openpilot.system.asius.appd import peer_methods
from openpilot.system.athena.rpc import handle
from openpilot.system.webrtc import helpers

LEASE = 'a' * 48
OFFER = {'sdp': 'v=0\r\n', 'cameras': ['road'], 'bridgeServicesOut': [], 'inCar': True}


def call(method, owner='app', **params):
  return json.loads(handle({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}, peer_methods(owner)))


class TestLocalVideo(unittest.TestCase):
  def _stream_mocks(self):
    wifi = mock.Mock(return_value={'address': '192.168.43.1'})
    post = mock.Mock(return_value={'sdp': 'answer', 'type': 'answer'})
    return (
      wifi,
      post,
      mock.patch.object(local_video, 'wifi', wifi),
      mock.patch.object(helpers, 'wait_for_webrtcd', mock.Mock()),
      mock.patch.object(helpers, 'post_stream_request', post),
    )

  def test_local_stream_checks_the_lease_and_answers_on_the_hotspot(self):
    wifi, post, p1, p2, p3 = self._stream_mocks()
    with p1, p2, p3:
      assert call('startStream', owner='app', lease=LEASE, **OFFER)['result']['type'] == 'answer'
      wifi.assert_called_once_with('app', 'check', LEASE)
      body = post.call_args.args[0]
      assert body.local_address == '192.168.43.1' and body.cameras == ['road'] and body.in_car
      assert body.bridge_services_in == [] and body.bridge_services_out == []

  def test_local_can_stream_checks_the_lease_and_answers_on_the_hotspot(self):
    wifi, post, p1, p2, p3 = self._stream_mocks()
    with p1, p2, p3:
      can_offer = {'sdp': 'v=0\r\n', 'cameras': [], 'bridgeServicesOut': ['can', 'carParams']}
      assert call('startStream', owner='app', lease=LEASE, **can_offer)['result']['type'] == 'answer'
      wifi.assert_called_once_with('app', 'check', LEASE)
      body = post.call_args.args[0]
      assert body.local_address == '192.168.43.1' and body.cameras == [] and not body.in_car
      assert body.bridge_services_in == [] and body.bridge_services_out == ['can', 'carParams']

  def test_invalid_requests_never_start_a_stream(self):
    for params in (
      dict(OFFER, lease='short'),
      dict(OFFER, lease=LEASE, cameras=['unknown']),
      dict(OFFER, lease=LEASE, bridgeServicesOut=['can']),
      {'sdp': 'v=0\r\n', 'cameras': [], 'bridgeServicesOut': ['deviceState'], 'lease': LEASE},
      dict(OFFER, lease=LEASE, privateLive='h264'),  # the replaced private Live protocol is gone
    ):
      with self.subTest(params=params):
        _, post, p1, p2, p3 = self._stream_mocks()
        with p1, p2, p3:
          assert 'error' in call('startStream', **params)
          post.assert_not_called()

  def test_internet_stream_does_not_bind_to_the_hotspot(self):
    _, post, p1, p2, p3 = self._stream_mocks()
    with p1, p2, p3:
      assert call('startStream', **OFFER)['result']['type'] == 'answer'
      assert post.call_args.args[0].local_address is None

  def test_lease_methods_pass_the_owner(self):
    wifi = mock.Mock(return_value={'ssid': 'Asius-Live-1', 'password': 'p', 'lease': LEASE, 'address': '192.168.43.1'})
    with mock.patch.object(local_video, 'wifi', wifi):
      assert call('startLocalVideo', owner='phone')['result']['ssid'] == 'Asius-Live-1'
      assert call('renewLocalVideo', owner='phone', lease=LEASE)['result'] is None
      assert call('stopLocalVideo', owner='phone', lease=LEASE)['result'] is None
      assert [c.args for c in wifi.call_args_list] == [('phone', 'start'), ('phone', 'renew', LEASE), ('phone', 'stop', LEASE)]

  def test_helper_errors_reach_the_app(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = Path(tmp)
      helper = tmp_path / 'vamos-local-video'
      helper.write_text('')
      with mock.patch.object(local_video, 'HELPER', helper), \
           mock.patch.object(local_video.subprocess, 'run', mock.Mock(return_value=mock.Mock(returncode=0, stdout='{"error": "Another app is using it"}'))):
        with self.assertRaisesRegex(RuntimeError, 'Another app'):
          local_video.wifi('app', 'start')
      with mock.patch.object(local_video, 'HELPER', tmp_path / 'missing'):
        with self.assertRaisesRegex(ValueError, 'Update VamOS'):
          local_video.wifi('app', 'start')
