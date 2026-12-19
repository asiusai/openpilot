import json
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from openpilot.system.asius import methods
from openpilot.system.asius.appd import BUSY_BLOCKED_METHODS, DEVICE_BUSY, READ_METHODS, busy_reason, dispatch_call, method_names, peer_methods
from openpilot.system.athena.rpc import handle
from openpilot.system.webrtc import helpers

OFFER = {'sdp': 'v=0\r\n', 'cameras': ['road'], 'bridgeServicesOut': []}


class TestRoles(unittest.TestCase):
  def test_read_methods_are_registered(self):
    assert READ_METHODS <= set(method_names())
    assert BUSY_BLOCKED_METHODS <= set(method_names())
    assert {'claimHttpRequest', 'sendHttpResponse'} <= set(method_names())
    assert not {'setParams', 'installSoftwareUpdate', 'setStorageHost', 'setOnboarding', 'claimHttpRequest', 'sendHttpResponse'} & READ_METHODS

  def test_only_write_role_sends_joystick(self):
    post = mock.Mock(return_value={'sdp': 'answer', 'type': 'answer'})
    not_car = methods._car_capnp.CarParams.new_message(notCar=True).to_bytes()
    with mock.patch.object(helpers, 'wait_for_webrtcd', mock.Mock()), \
         mock.patch.object(helpers, 'post_stream_request', post), \
         mock.patch.object(methods.Params, 'get', lambda self, key, *args, **kwargs: not_car if key == 'CarParamsPersistent' else None):
      for role, joystick in (('write', ['testJoystick']), ('read', [])):
        reply = json.loads(handle({'jsonrpc': '2.0', 'id': 1, 'method': 'startStream', 'params': OFFER}, peer_methods('app', role)))
        assert reply['result']['type'] == 'answer'
        assert post.call_args.args[0].bridge_services_in == joystick

  def test_busy_reason_blocks_only_on_engagement(self):
    class FakeSM:
      def __init__(self, *, enabled=False, controls=False, started=False, ign_line=False, ign_can=False):
        self.alive = {'selfdriveState': enabled, 'deviceState': True, 'pandaStates': True}
        self._data = {
          'selfdriveState': SimpleNamespace(enabled=enabled),
          'deviceState': SimpleNamespace(started=started),
          'pandaStates': [SimpleNamespace(ignitionLine=ign_line, ignitionCan=ign_can, controlsAllowed=controls)],
        }

      def __getitem__(self, key):
        return self._data[key]

    # Ignition or onroad alone must never block (cars may only power the device with ignition on).
    assert busy_reason(cast(Any, FakeSM())) is None
    assert busy_reason(cast(Any, FakeSM(started=True))) is None
    assert busy_reason(cast(Any, FakeSM(ign_line=True))) is None
    assert busy_reason(cast(Any, FakeSM(ign_can=True))) is None
    assert busy_reason(cast(Any, FakeSM(enabled=True, started=True))) == 'engaged'
    assert busy_reason(cast(Any, FakeSM(controls=True, started=True))) == 'engaged'

  def test_busy_blocked_methods_refused_while_engaged(self):
    for method in sorted(BUSY_BLOCKED_METHODS):
      reply = dispatch_call({'id': 7, 'method': method, 'params': {}, 'role': 'write', 'sender': 'app'}, busy='engaged')
      assert reply == {
        'type': 'result',
        'id': 7,
        'error': {'code': DEVICE_BUSY, 'message': 'Device is busy: engaged', 'data': {'reason': 'engaged'}},
      }

  def test_legacy_ssh_params_are_blocked(self):
    assert {'SshEnabled', 'GithubSshKeys', 'GithubUsername'} <= methods.SAVE_PARAMS_BLOCKED_KEYS
    assert {'SshEnabled', 'GithubSshKeys', 'GithubUsername'} <= methods.READ_PARAMS_BLOCKED_KEYS
