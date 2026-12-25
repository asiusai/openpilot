import unittest
from unittest import mock

from openpilot.system.asius import service_registration as registration


class Keys:
  identity = "52yB3TkPVYr5Mgj4WRV8kCdpN1wdnRWvYFVBdaNZBVtb"

  def authorization(self, method, url, body):
    return "Asius signed"


class Params:
  def __init__(self):
    self.values = {}

  def put(self, key, value, block=False):
    self.values[key] = value

  def put_bool(self, key, value, block=False):
    self.values[key] = value


def response(status, payload):
  return mock.Mock(ok=200 <= status < 300, status_code=status, json=mock.Mock(return_value=payload))


class TestServiceRegistration(unittest.TestCase):
  def test_registration_sends_the_turnstile_token_in_its_own_header(self):
    with mock.patch.object(registration, "device_keys", return_value=Keys()), \
         mock.patch.object(registration.requests, "post", return_value=response(201, {"registered": True, "created": True})) as post:
      params = Params()
      result = registration.set_storage_host("https://storage.asius.ai", registration.SERVICE_TERMS, params=params, verification="0.token-from-app")
    assert result == {"storage": "https://storage.asius.ai"}
    url = post.call_args.args[0]
    headers = post.call_args.kwargs["headers"]
    assert url == f"https://api.asius.ai/v1/devices/{Keys.identity}/registration"
    assert headers["asius-turnstile-token"] == "0.token-from-app"
    assert headers["authorization"] == "Asius signed"
    # The signed body holds only the terms.
    assert post.call_args.kwargs["data"] == b'{"terms":"2026-12-15"}'
    assert params.values["StorageHost"] == "https://storage.asius.ai"

  def test_registration_errors_explain_the_verification(self):
    for code, message in (("verification_required", "Complete the verification"), ("verification_failed", "verification failed")):
      with self.subTest(code=code):
        with mock.patch.object(registration, "device_keys", return_value=Keys()), \
             mock.patch.object(registration.requests, "post", return_value=response(403, {"error": {"code": code, "message": "x"}})):
          with self.assertRaisesRegex(RuntimeError, message):
            registration.set_storage_host("https://storage.asius.ai", registration.SERVICE_TERMS, params=Params(), verification="token")

  def test_registration_refuses_a_malformed_token_before_any_request(self):
    with mock.patch.object(registration, "device_keys", return_value=Keys()), mock.patch.object(registration.requests, "post") as post:
      for token in ("", "has space", "x" * 2049, "line\nbreak"):
        with self.assertRaisesRegex(ValueError, "verification"):
          registration.set_storage_host("https://storage.asius.ai", registration.SERVICE_TERMS, params=Params(), verification=token)
    post.assert_not_called()
