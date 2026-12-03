"""Bluetooth pairing mode: a deadline in Params, ended by ignition or expiry.

Kept apart from bluetoothd: ledd reads it 60 times a second and must not load the BLE stack.
"""
import time

from openpilot.common.params import Params
from openpilot.system.asius.access_policy import ignition_state, require_ignition_off
from openpilot.system.asius.pairing_confirmation import announce

PAIRING_MODE_SECONDS = 120
BLUETOOTH_PAIRING_UNTIL_PARAM = "BluetoothPairingUntil"


def enable_pairing_mode(duration_seconds: int = PAIRING_MODE_SECONDS) -> int:
  try:
    require_ignition_off()
  except PermissionError:
    if ignition_state() is True:
      announce('ignition_on')
    raise
  pairing_until = int(time.monotonic()) + duration_seconds
  Params().put(BLUETOOTH_PAIRING_UNTIL_PARAM, pairing_until, block=True)
  announce('started')
  return pairing_until


def disable_pairing_mode(completed: bool = False) -> None:
  if Params().get(BLUETOOTH_PAIRING_UNTIL_PARAM) is not None:
    announce('success' if completed else 'failed')
  Params().remove(BLUETOOTH_PAIRING_UNTIL_PARAM)


def pairing_mode_active() -> bool:
  if ignition_state() is not False:
    disable_pairing_mode()
    return False
  pairing_until = Params().get(BLUETOOTH_PAIRING_UNTIL_PARAM)
  active = isinstance(pairing_until, int) and pairing_until > time.monotonic()
  if not active and pairing_until is not None:
    disable_pairing_mode()
  return active
