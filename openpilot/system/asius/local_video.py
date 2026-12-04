"""Live video over the device hotspot, for when the device has no internet. VamOS owns the access point."""
import json
from pathlib import Path
import subprocess

from openpilot.system.athena.rpc import Dispatcher, regex

HELPER = Path('/usr/bin/vamos-local-video')
LEASE = regex(r'[0-9a-f]{48}')


def wifi(owner: str, action: str, lease: str = '') -> dict:
  if not HELPER.is_file():
    raise ValueError('Update VamOS to use the device hotspot')
  response = subprocess.run(['sudo', '-n', str(HELPER)], input=json.dumps({'owner': owner, 'action': action, 'lease': lease}),
                            capture_output=True, text=True, timeout=45)
  try:
    result = json.loads(response.stdout)
  except ValueError:
    raise RuntimeError('The device hotspot did not respond') from None
  if response.returncode or result.get('error'):
    raise RuntimeError(result.get('error', 'The device hotspot failed'))
  return result


def methods(owner: str) -> Dispatcher:
  """One app owns the hotspot. Its credentials and lease go only to that app, over its encrypted session."""
  from openpilot.system.asius.methods import STREAM_VALIDATORS, start_stream
  local = Dispatcher()

  @local.add_method
  def startLocalVideo() -> dict:
    return wifi(owner, 'start')

  @local.add_method(lease=LEASE)
  def renewLocalVideo(lease: str) -> dict:
    return wifi(owner, 'renew', lease)

  @local.add_method(lease=LEASE)
  def stopLocalVideo(lease: str) -> dict:
    return wifi(owner, 'stop', lease)

  @local.add_method(lease=LEASE, **STREAM_VALIDATORS)
  def startLocalStream(lease: str, sdp: str, cameras: list[str], bridge_services_out: list[str], enabled: bool = True,
                       inCar: bool = False, privateLive: str | None = None) -> dict:
    address = wifi(owner, 'check', lease)['address']
    return start_stream(sdp, cameras, bridge_services_out, enabled, inCar, privateLive, local_address=address)

  return local
