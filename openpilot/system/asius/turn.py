"""Prepare live video through a registered device, never an app-issued proof."""
import json

import requests

from openpilot.system.asius.identity import get_device_identity
from openpilot.system.asius.relayd import sign_jwt
from openpilot.system.asius.service_hosts import api_origin

TURN_PATH = '/v1/turn/credentials'


def prepare_live(phone_online: bool = True) -> dict:
  if not phone_online:
    return {'mode': 'unavailable', 'error': 'Connect the app to the internet to use Live.'}

  token = sign_jwt({'type': 'turn', 'aud': 'asius-turn', 'identity': get_device_identity(),
                    'method': 'POST', 'path': TURN_PATH}, expiry_seconds=60)
  try:
    with requests.post(api_origin() + TURN_PATH, headers={'Authorization': f'Bearer {token}'}, timeout=(3, 6),
                       allow_redirects=False, stream=True) as response:
      if response.status_code != 200:
        error = {
          401: 'Device TURN authentication failed. Check the device clock and software.',
          403: 'Enable Asius services on the device to use internet video.',
          429: 'Video connection limit reached. Try again in one minute.',
        }.get(response.status_code, 'Video connection service is unavailable. Try again.')
        return {'mode': 'unavailable', 'error': error}
      body = bytearray()
      for chunk in response.iter_content(4096):
        body.extend(chunk)
        if len(body) > 32768:
          raise ValueError('Oversized TURN response')
      credentials = json.loads(body)
      servers, expires = credentials['iceServers'], credentials['expiresAt']
      return {'mode': 'internet', 'iceServers': servers, 'expiresAt': expires}
  except RuntimeError as error:
    return {'mode': 'unavailable', 'error': str(error)}
  except requests.exceptions.SSLError:
    return {'mode': 'unavailable', 'error': 'Cannot verify the video service. Check the device clock.'}
  except (requests.ConnectionError, requests.Timeout):
    return {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}
  except (requests.RequestException, ValueError, KeyError, TypeError):
    return {'mode': 'unavailable', 'error': 'Invalid response from the video connection service. Try again.'}
