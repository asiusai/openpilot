"""Service selection for an already authorized app. The VamOS agent signs the registration proof and sets the API host."""

from openpilot.common.params import Params
from openpilot.system.asius.service_hosts import service_host


def set_service_hosts(api: str, storage: str, params=None) -> dict:
  # The agent stores api and forwards both hosts. The program keeps only the storage host.
  params = params if params is not None else Params()
  storage = service_host(storage, 'https')
  # An empty URL disables uploads. Disable them before the host changes.
  params.put_bool('StorageUploadEnabled', False, block=True)
  params.put('StorageHost', storage, block=True)
  params.put_bool('StorageUploadEnabled', bool(storage), block=True)
  return {'storage': storage}
