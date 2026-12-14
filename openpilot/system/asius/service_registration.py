"""Device proofs and service selection for an already authorized app."""
import re

from openpilot.common.params import Params
from openpilot.common.version import terms_version
from openpilot.system.asius.access_policy import require_ignition_off
from openpilot.system.asius.service_hosts import service_host

TERMS_VERSION = '2026-10-22'


def registration_proof(challenge: str, terms: str, params=None) -> str:
  if not isinstance(challenge, str) or not re.fullmatch('[a-f0-9]{64}', challenge):
    raise ValueError('Invalid registration challenge')
  if terms != TERMS_VERSION:
    raise ValueError('Service terms changed. Update the app and device.')
  params = params if params is not None else Params()
  if params.get('HasAcceptedTerms') != terms_version:
    raise PermissionError('Accept the current openpilot terms before service registration')
  from openpilot.system.asius.identity import get_device_identity
  from openpilot.system.asius.relayd import sign_jwt
  payload = {'type': 'service-registration', 'aud': 'asius-services', 'device': get_device_identity(),
             'challenge': challenge, 'terms': terms, 'openpilotTerms': terms_version}
  serial = (params.get('HardwareSerial') or '').strip()
  if re.fullmatch('[A-Za-z0-9._-]{1,64}', serial):
    payload['serial'] = serial
  return sign_jwt(payload, expiry_seconds=300)


def set_service_hosts(api: str, storage: str, params=None) -> dict:
  params = params if params is not None else Params()
  require_ignition_off()
  api, storage = service_host(api, 'https'), service_host(storage, 'https')
  # Empty URL parameters resolve to defaults. Disable services before changing their hosts.
  params.put_bool('ApiEnabled', False, block=True)
  params.put_bool('StorageUploadEnabled', False, block=True)
  params.put('ApiHost', api, block=True)
  params.put('StorageHost', storage, block=True)
  params.put_bool('ApiEnabled', bool(api), block=True)
  params.put_bool('StorageUploadEnabled', bool(storage), block=True)
  return {'api': api, 'storage': storage}
