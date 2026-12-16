import json
from unittest.mock import Mock

import pytest

from openpilot.system.asius import local_video
from openpilot.system.asius.programd import peer_methods
from openpilot.system.athena.rpc import handle
from openpilot.system.webrtc import helpers

LEASE = 'a' * 48
OFFER = {'sdp': 'v=0\r\n', 'cameras': ['road'], 'bridgeServicesOut': [], 'inCar': True}


def call(method, owner='app', **params):
  return json.loads(handle({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}, peer_methods(owner)))


@pytest.fixture
def stream(monkeypatch):
  wifi = Mock(return_value={'address': '192.168.43.1'})
  post = Mock(return_value={'sdp': 'answer', 'type': 'answer'})
  monkeypatch.setattr(local_video, 'wifi', wifi)
  monkeypatch.setattr(helpers, 'wait_for_webrtcd', Mock())
  monkeypatch.setattr(helpers, 'post_stream_request', post)
  return wifi, post


def test_local_stream_checks_the_lease_and_answers_on_the_hotspot(stream):
  wifi, post = stream
  assert call('startLocalStream', owner='app', lease=LEASE, **OFFER)['result']['type'] == 'answer'
  wifi.assert_called_once_with('app', 'check', LEASE)
  body = post.call_args.args[0]
  assert body.local_address == '192.168.43.1' and body.cameras == ['road'] and body.in_car
  assert body.bridge_services_in == [] and body.bridge_services_out == []


@pytest.mark.parametrize('params', [
  dict(OFFER, lease='short'),
  dict(OFFER, lease=LEASE, cameras=['unknown']),
  dict(OFFER, lease=LEASE, privateLive='h264'),  # the replaced private Live protocol is gone
])
def test_invalid_requests_never_start_a_stream(stream, params):
  _, post = stream
  assert 'error' in call('startLocalStream', **params)
  post.assert_not_called()


def test_internet_stream_does_not_bind_to_the_hotspot(stream):
  _, post = stream
  assert call('startStream', **OFFER)['result']['type'] == 'answer'
  assert post.call_args.args[0].local_address is None


def test_lease_methods_pass_the_owner(monkeypatch):
  wifi = Mock(return_value={'ssid': 'Asius-Live-1', 'password': 'p', 'lease': LEASE, 'address': '192.168.43.1'})
  monkeypatch.setattr(local_video, 'wifi', wifi)
  assert call('startLocalVideo', owner='phone')['result']['ssid'] == 'Asius-Live-1'
  assert call('renewLocalVideo', owner='phone', lease=LEASE)['result'] is None
  assert call('stopLocalVideo', owner='phone', lease=LEASE)['result'] is None
  assert [c.args for c in wifi.call_args_list] == [('phone', 'start'), ('phone', 'renew', LEASE), ('phone', 'stop', LEASE)]


def test_helper_errors_reach_the_app(monkeypatch, tmp_path):
  helper = tmp_path / 'vamos-local-video'
  helper.write_text('')
  monkeypatch.setattr(local_video, 'HELPER', helper)
  monkeypatch.setattr(local_video.subprocess, 'run', Mock(return_value=Mock(returncode=0, stdout='{"error": "Another app is using it"}')))
  with pytest.raises(RuntimeError, match='Another app'):
    local_video.wifi('app', 'start')
  monkeypatch.setattr(local_video, 'HELPER', tmp_path / 'missing')
  with pytest.raises(ValueError, match='Update VamOS'):
    local_video.wifi('app', 'start')
