"""The selected Asius API host. It serves the relay, registration, navigation and TURN."""
from urllib.parse import urlsplit

from openpilot.common.params import Params

DISABLED = 'Asius API is disabled. Use Bluetooth or select an API server in the app.'


def service_host(value: str, scheme: str) -> str:
  if not isinstance(value, str):
    raise ValueError('Invalid service URL')
  text = value.strip()
  if not text:
    return ''
  url = urlsplit(text)
  if (any(c.isspace() or c in '\\?#' for c in text) or url.scheme != scheme or not url.hostname or url.username is not None or url.password is not None
      or url.path not in ('', '/') or not (-1 <= (url.port or -1) <= 65535)):
    raise ValueError('Use a secure service URL without a path or credentials')
  return text.rstrip('/')


def api_origin(params=None) -> str:
  params = params if params is not None else Params()
  if not params.get('ApiEnabled', return_default=True):
    raise RuntimeError(DISABLED)
  origin = service_host(params.get('ApiHost', return_default=True) or '', 'https')
  if not origin:
    raise RuntimeError(DISABLED)
  return origin


def relay_url(origin: str) -> str:
  origin = service_host(origin, 'https')
  if not origin:
    raise ValueError('API URL must use https://')
  return 'wss://' + origin.removeprefix('https://')
