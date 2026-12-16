"""Encoding helpers for Asius messages. The VamOS agent owns relay and app sessions."""
import base64
import json


def canonical(value):
  return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def b64(value):
  return base64.urlsafe_b64encode(value).decode().rstrip('=')


def unb64(value):
  if not isinstance(value, str):
    raise ValueError('Invalid encoded bytes')
  return base64.b64decode(value + '=' * (-len(value) % 4), altchars=b'-_', validate=True)


def message_nonce(counter):
  if type(counter) is not int or not 1 <= counter < (1 << 20):
    raise ValueError('Invalid message counter')
  return counter.to_bytes(12, 'big')
