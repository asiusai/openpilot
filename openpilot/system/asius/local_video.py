"""Live video over the device hotspot, for when the device has no internet. VamOS owns the access point."""
from openpilot.system.asius.vamos import AgentError, touch_webrtcd_demand, vamos_request
from openpilot.system.athena.rpc import Dispatcher, regex

LEASE = regex(r'[0-9a-f]{48}')


def wifi(owner: str, action: str, lease: str = '') -> dict:
  try:
    return vamos_request('localVideo', {'owner': owner, 'action': action, 'lease': lease}, timeout=45.0)
  except AgentError as e:
    raise RuntimeError(str(e)) from None


def methods(owner: str) -> Dispatcher:
  """One app owns the hotspot. Its credentials and lease go only to that app, over its encrypted session."""
  local = Dispatcher()

  @local.add_method
  def startLocalVideo() -> dict:
    touch_webrtcd_demand()
    return wifi(owner, 'start')

  @local.add_method(lease=LEASE)
  def renewLocalVideo(lease: str) -> None:
    wifi(owner, 'renew', lease)

  @local.add_method(lease=LEASE)
  def stopLocalVideo(lease: str) -> None:
    wifi(owner, 'stop', lease)

  return local
