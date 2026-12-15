"""Service selection for an already authorized app. The VamOS agent signs the registration proof."""

from openpilot.common.params import Params
from openpilot.system.asius.service_hosts import service_host


def set_service_hosts(api: str, storage: str, params=None) -> dict:
  params = params if params is not None else Params()
  api, storage = service_host(api, 'https'), service_host(storage, 'https')
  # Empty URL parameters resolve to defaults. Disable services before changing their hosts.
  params.put_bool('ApiEnabled', False, block=True)
  params.put_bool('StorageUploadEnabled', False, block=True)
  params.put('ApiHost', api, block=True)
  params.put('StorageHost', storage, block=True)
  params.put_bool('ApiEnabled', bool(api), block=True)
  params.put_bool('StorageUploadEnabled', bool(storage), block=True)
  return {'api': api, 'storage': storage}
