import json
from unittest.mock import Mock

from openpilot.system.asius import methods
from openpilot.system.asius.appd import READ_METHODS, busy_reason, method_names, peer_methods
from openpilot.system.athena.rpc import handle
from openpilot.system.webrtc import helpers

OFFER = {'sdp': 'v=0\r\n', 'cameras': ['road'], 'bridgeServicesOut': []}


def test_read_methods_are_registered():
  assert READ_METHODS <= set(method_names())
  assert not {'setParams', 'installSoftwareUpdate', 'setStorageHost', 'setOnboarding'} & READ_METHODS


def test_only_write_role_sends_joystick(monkeypatch):
  post = Mock(return_value={'sdp': 'answer', 'type': 'answer'})
  monkeypatch.setattr(helpers, 'wait_for_webrtcd', Mock())
  monkeypatch.setattr(helpers, 'post_stream_request', post)
  not_car = methods._car_capnp.CarParams.new_message(notCar=True).to_bytes()
  monkeypatch.setattr(methods.Params, 'get', lambda self, key, *args, **kwargs: not_car if key == 'CarParamsPersistent' else None)
  for role, joystick in (('write', ['testJoystick']), ('read', [])):
    reply = json.loads(handle({'jsonrpc': '2.0', 'id': 1, 'method': 'startStream', 'params': OFFER}, peer_methods('app', role)))
    assert reply['result']['type'] == 'answer'
    assert post.call_args.args[0].bridge_services_in == joystick


def test_busy_reason_covers_ignition_and_engagement():
  from types import SimpleNamespace

  class FakeSM:
    def __init__(self, *, enabled=False, started=False, ign_line=False, ign_can=False):
      self.alive = {'selfdriveState': enabled, 'deviceState': True, 'pandaStates': True}
      self._data = {
        'selfdriveState': SimpleNamespace(enabled=enabled),
        'deviceState': SimpleNamespace(started=started),
        'pandaStates': [SimpleNamespace(ignitionLine=ign_line, ignitionCan=ign_can)],
      }
    def __getitem__(self, key):
      return self._data[key]

  assert busy_reason(FakeSM()) is None
  assert busy_reason(FakeSM(started=True)) == 'ignition'
  assert busy_reason(FakeSM(ign_line=True)) == 'ignition'
  assert busy_reason(FakeSM(ign_can=True)) == 'ignition'
  assert busy_reason(FakeSM(enabled=True, started=True)) == 'engaged'
