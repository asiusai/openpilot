"""Prepare live video through a registered device, never an app-issued proof."""
import json

import requests

from openpilot.system.asius.vamos import device_keys
from openpilot.system.asius.service_hosts import api_origin

TURN_PATH = '/v1/turn/credentials'
TURN_TIMEOUT = (5, 10)
TURN_ATTEMPTS = 2


def prepare_live(phone_online: bool = True) -> dict:
  if not phone_online:
    return {'mode': 'unavailable', 'error': 'Connect the app to the internet to use Live.'}

  try:
    url = api_origin() + TURN_PATH
  except RuntimeError as error:
    return {'mode': 'unavailable', 'error': str(error)}

  for attempt in range(TURN_ATTEMPTS):
    try:
      with requests.post(url, headers={'Authorization': device_keys().authorization('POST', url)}, timeout=TURN_TIMEOUT,
                         allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
          try:
            code = response.json()['error']['code']
          except (ValueError, KeyError, TypeError):
            code = 'internal'
          error = {
            'unauthorized': 'Device TURN authentication failed. Update the device software.',
            'clock_skew': 'Device TURN authentication failed. Check the device clock.',
            'registration_required': 'Enable Asius services on the device to use internet video.',
            'rate_limited': 'Video connection limit reached. Try again in one minute.',
          }.get(code, 'Video connection service is unavailable. Try again.')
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
      if attempt + 1 < TURN_ATTEMPTS:
        continue
      return {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}
    except (requests.RequestException, ValueError, KeyError, TypeError):
      return {'mode': 'unavailable', 'error': 'Invalid response from the video connection service. Try again.'}
  return {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}
