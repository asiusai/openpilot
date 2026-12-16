"""The selected Asius API host. It serves registration, navigation and TURN."""
import os
from pathlib import Path
from urllib.parse import urlsplit

AGENT_SETTINGS = Path(os.environ.get('VAMOS_DATA', '/data/vamos')) / 'settings'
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


def read_agent_setting(key: str, default: str) -> str:
  try:
    return (AGENT_SETTINGS / key).read_text()
  except FileNotFoundError:
    return default


def api_origin() -> str:
  # The VamOS agent owns ApiHost and ApiEnabled (setServiceHosts). Defaults match the agent.
  if read_agent_setting('ApiEnabled', '1')[:1] != '1':
    raise RuntimeError(DISABLED)
  origin = service_host(read_agent_setting('ApiHost', 'https://api.asius.ai'), 'https')
  if not origin:
    raise RuntimeError(DISABLED)
  return origin
