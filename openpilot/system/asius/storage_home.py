"""Publish the selected storage server so viewers of private and public recordings can find it."""
import json
import threading

import requests

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.service_hosts import api_origin

_published: tuple[str, str] | None = None


def run(exit_event: threading.Event, params: Params) -> None:
  while not exit_event.is_set():
    publish(params)
    exit_event.wait(30)


def publish(params: Params) -> None:
  global _published
  try:
    api, storage = api_origin(), params.get('StorageHost', return_default=True)
    if _published == (api, storage):
      return
    from openpilot.system.asius.vamos import device_keys
    keys = device_keys()
    url = f'{api}/v1/devices/{keys.identity}/storage'
    body = json.dumps({'storage': storage}, separators=(',', ':')).encode()
    response = requests.put(url, data=body, headers={'Authorization': keys.authorization('PUT', url, body), 'Content-Type': 'application/json'},
                            timeout=10, allow_redirects=False)
    if response.status_code != 200:
      cloudlog.event('storage_home.publish_failed', status=response.status_code)
      return
    _published = (api, storage)
  except RuntimeError:
    pass  # The API is disabled.
  except Exception:
    cloudlog.exception('storage_home.publish_exception')
