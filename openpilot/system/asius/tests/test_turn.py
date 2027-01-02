import json
import unittest
from unittest.mock import MagicMock, patch

import requests

from openpilot.system.asius import turn
from openpilot.system.asius.vamos import wall_time


class _FakeResponse:
  def __init__(self, status_code: int, payload: dict | None = None):
    self.status_code = status_code
    self._payload = payload or {}

  def __enter__(self):
    return self

  def __exit__(self, *args):
    return False

  def json(self):
    return self._payload

  def iter_content(self, chunk_size: int = 4096):
    yield json.dumps(self._payload).encode()


class TestTurn(unittest.TestCase):
  def setUp(self):
    turn._clear_cache()

  def test_retries_once_on_timeout_with_fresh_auth(self):
    keys = MagicMock()
    keys.authorization.side_effect = ['Asius sig1', 'Asius sig2']
    reply = {'iceServers': [{'urls': ['turn:turn.example:3478']}], 'expiresAt': int(wall_time() * 1000) + 3600_000}
    post = MagicMock(side_effect=[requests.ReadTimeout('slow'), _FakeResponse(200, reply)])

    with patch.object(turn, 'api_origin', return_value='https://api.asius.ai'), \
         patch.object(turn, 'device_keys', return_value=keys), \
         patch.object(turn.requests, 'post', post):
      result = turn.prepare_live(True)

    assert result == {'mode': 'internet', 'iceServers': reply['iceServers'], 'expiresAt': reply['expiresAt']}
    assert post.call_count == 2
    assert post.call_args_list[0].kwargs['headers']['Authorization'] == 'Asius sig1'
    assert post.call_args_list[1].kwargs['headers']['Authorization'] == 'Asius sig2'
    assert post.call_args_list[0].kwargs['timeout'] == turn.TURN_TIMEOUT

  def test_returns_unreachable_after_exhausting_retries(self):
    keys = MagicMock()
    keys.authorization.return_value = 'Asius sig'
    post = MagicMock(side_effect=requests.ConnectionError('offline'))

    with patch.object(turn, 'api_origin', return_value='https://api.asius.ai'), \
         patch.object(turn, 'device_keys', return_value=keys), \
         patch.object(turn.requests, 'post', post):
      result = turn.prepare_live(True)

    assert post.call_count == turn.TURN_ATTEMPTS
    assert result == {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}

  def test_retries_on_transient_502_upstream_failed(self):
    keys = MagicMock()
    keys.authorization.side_effect = ['Asius sig1', 'Asius sig2']
    reply = {'iceServers': [{'urls': ['turn:turn.example:3478']}], 'expiresAt': int(wall_time() * 1000) + 3600_000}
    post = MagicMock(side_effect=[_FakeResponse(502, {'error': {'code': 'upstream_failed'}}), _FakeResponse(200, reply)])

    with patch.object(turn, 'api_origin', return_value='https://api.asius.ai'), \
         patch.object(turn, 'device_keys', return_value=keys), \
         patch.object(turn.requests, 'post', post):
      result = turn.prepare_live(True)

    assert result == {'mode': 'internet', 'iceServers': reply['iceServers'], 'expiresAt': reply['expiresAt']}
    assert post.call_count == 2
    assert post.call_args_list[0].kwargs['headers']['Authorization'] == 'Asius sig1'
    assert post.call_args_list[1].kwargs['headers']['Authorization'] == 'Asius sig2'

  def test_reuses_cached_credentials_only_while_online(self):
    keys = MagicMock()
    keys.authorization.return_value = 'Asius sig1'
    reply = {'iceServers': [{'urls': ['turn:turn.example:3478']}], 'expiresAt': int(wall_time() * 1000) + 3600_000}
    post = MagicMock(return_value=_FakeResponse(200, reply))
    head = MagicMock(side_effect=[_FakeResponse(200), requests.ConnectionError('offline')])

    with patch.object(turn, 'api_origin', return_value='https://api.asius.ai'), \
         patch.object(turn, 'device_keys', return_value=keys), \
         patch.object(turn.requests, 'post', post), \
         patch.object(turn.requests, 'head', head):
      first = turn.prepare_live(True)
      second = turn.prepare_live(True)
      offline = turn.prepare_live(True)

    assert first == second == {'mode': 'internet', 'iceServers': reply['iceServers'], 'expiresAt': reply['expiresAt']}
    assert post.call_count == 1
    assert head.call_count == 2
    assert offline == {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}

  def test_returns_unavailable_when_api_disabled(self):
    with patch.object(turn, 'api_origin', side_effect=RuntimeError('Asius API is disabled.')):
      result = turn.prepare_live(True)
    assert result == {'mode': 'unavailable', 'error': 'Asius API is disabled.'}


if __name__ == '__main__':
  unittest.main()
