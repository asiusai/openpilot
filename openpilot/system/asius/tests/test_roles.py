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

  def test_authorized_apps_permissions_and_storage_filtering(self):
    import os
    import tempfile
    from pathlib import Path
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519
    from openpilot.system.asius import identity, vamos
    from openpilot.system.asius.session import b64

    def mkpeer():
      n = int.from_bytes(os.urandom(32), 'big')
      chars = []
      while n:
        n, r = divmod(n, 58)
        chars.append(identity.BASE58[r])
      pub = ''.join(reversed(chars)).rjust(44, identity.BASE58[0])
      storage = b64(mlkem.MLKEM768PrivateKey.generate().public_key().public_bytes_raw() +
                    x25519.X25519PrivateKey.generate().public_key().public_bytes_raw())
      return pub, storage

    full_k, full_s = mkpeer()
    read_only_k, read_only_s = mkpeer()
    storage_k, storage_s = mkpeer()
    legacy_k, legacy_s = mkpeer()
    expiring_k, expiring_s = mkpeer()
    now = [1_800_000_000.0]
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / 'authorized-apps.json'
      path.write_text(json.dumps({
        full_k: {'publicKey': full_k, 'storagePublicKey': full_s, 'permissions': {'storage': True, 'read': True, 'write': True}},
        read_only_k: {'publicKey': read_only_k, 'storagePublicKey': read_only_s, 'permissions': {'storage': False, 'read': True, 'write': False}},
        storage_k: {'publicKey': storage_k, 'storagePublicKey': storage_s, 'permissions': {'storage': True, 'read': False, 'write': False}},
        legacy_k: {'publicKey': legacy_k, 'storagePublicKey': legacy_s, 'role': 'read'},
        expiring_k: {
          'publicKey': expiring_k, 'storagePublicKey': expiring_s,
          'permissions': {'storage': True, 'read': True, 'write': False}, 'expiresAt': int(now[0]) + 60,
        },
      }))
      with mock.patch.object(vamos, 'AUTHORIZED_APPS', path), mock.patch.object(vamos, '_cache', None), mock.patch.object(vamos, 'wall_time', lambda: now[0]):
        loaded = vamos.load_authorized_apps()
        assert loaded[full_k]['permissions'] == {'storage': True, 'read': True, 'write': True}
        assert loaded[read_only_k]['permissions'] == {'storage': False, 'read': True, 'write': False}
        assert loaded[storage_k]['permissions'] == {'storage': True, 'read': False, 'write': False}
        assert loaded[legacy_k]['permissions'] == {'storage': True, 'read': True, 'write': False}
        assert loaded[expiring_k]['expiresAt'] == int(now[0]) + 60
        readers = sorted(k for k, app in loaded.items() if app['permissions']['storage'])
        writers = sorted(k for k, app in loaded.items() if app['permissions']['storage'] and app['permissions']['write'])
        assert readers == sorted([full_k, storage_k, legacy_k, expiring_k])
        assert writers == [full_k]
        # Cached load filters out the peer as soon as wall_time reaches expiresAt
        now[0] += 60
        loaded_after = vamos.load_authorized_apps()
        assert expiring_k not in loaded_after
        assert sorted(k for k, app in loaded_after.items() if app['permissions']['storage']) == sorted([full_k, storage_k, legacy_k])
