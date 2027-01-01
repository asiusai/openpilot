"""Prepare live video through a registered device, never an app-issued proof."""
import json
import threading
import time

import requests

from openpilot.system.asius.vamos import device_keys
from openpilot.system.asius.service_hosts import api_origin

TURN_PATH = '/v1/turn/credentials'
REACHABILITY_PATH = '/openapi.json'
TURN_TIMEOUT = (5, 10)
REACHABILITY_TIMEOUT = (2, 3)
TURN_ATTEMPTS = 3
# Reuse device-owned TURN credentials briefly when internet reachability is confirmed,
# avoiding repeated upstream TURN key lookups while still detecting offline transitions.
CACHE_TTL_MS = 15 * 60_000
CACHE_EXPIRY_MARGIN_MS = 5 * 60_000

_cache_lock = threading.Lock()
_cached: dict | None = None


def _clear_cache() -> None:
  global _cached
  with _cache_lock:
    _cached = None


def _get_cached(origin: str) -> dict | None:
  now_ms = int(time.time() * 1000)
  with _cache_lock:
    if (_cached is not None and _cached['origin'] == origin
        and now_ms < _cached['cachedUntil'] and now_ms < _cached['expiresAt'] - CACHE_EXPIRY_MARGIN_MS):
      return {'mode': 'internet', 'iceServers': _cached['iceServers'], 'expiresAt': _cached['expiresAt']}
  return None


def _store_cache(origin: str, servers: list, expires_at: int) -> None:
  global _cached
  now_ms = int(time.time() * 1000)
  with _cache_lock:
    _cached = {
      'origin': origin,
      'iceServers': servers,
      'expiresAt': expires_at,
      'cachedUntil': min(expires_at - CACHE_EXPIRY_MARGIN_MS, now_ms + CACHE_TTL_MS),
    }


def prepare_live(phone_online: bool = True) -> dict:
  if not phone_online:
    return {'mode': 'unavailable', 'error': 'Connect the app to the internet to use Live.'}

  try:
    origin = api_origin()
    url = origin + TURN_PATH
  except RuntimeError as error:
    return {'mode': 'unavailable', 'error': str(error)}

  cached = _get_cached(origin)
  if cached is not None:
    try:
      with requests.head(origin + REACHABILITY_PATH, timeout=REACHABILITY_TIMEOUT, allow_redirects=False) as probe:
        if probe.status_code < 500:
          return cached
    except requests.exceptions.SSLError:
      return {'mode': 'unavailable', 'error': 'Cannot verify the video service. Check the device clock.'}
    except (requests.ConnectionError, requests.Timeout):
      return {'mode': 'unavailable', 'error': 'Device cannot reach the video service. Check its internet connection and retry.'}
    except requests.RequestException:
      pass

  for attempt in range(TURN_ATTEMPTS):
    try:
      with requests.post(url, headers={'Authorization': device_keys().authorization('POST', url)}, timeout=TURN_TIMEOUT,
                         allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
          try:
            code = response.json()['error']['code']
          except (ValueError, KeyError, TypeError):
            code = 'internal'
          if (response.status_code >= 500 or code == 'upstream_failed') and attempt + 1 < TURN_ATTEMPTS:
            continue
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
        _store_cache(origin, servers, expires)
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
