"""Bluetooth pairing mode: a deadline in Params, ended by ignition or expiry.

Kept apart from bluetoothd: ledd reads it and must not load the BLE stack.
"""
import time

from openpilot.common.params import Params
from openpilot.system.asius.access_policy import ignition_state, require_ignition_off
from openpilot.system.asius.pairing_confirmation import announce

PAIRING_MODE_SECONDS = 120
BLUETOOTH_PAIRING_UNTIL_PARAM = "BluetoothPairingUntil"


def enable_pairing_mode() -> None:
  try:
    require_ignition_off()
  except PermissionError:
    if ignition_state() is True:
      announce('ignition_on')
    raise
  Params().put(BLUETOOTH_PAIRING_UNTIL_PARAM, int(time.monotonic()) + PAIRING_MODE_SECONDS, block=True)
  announce('started')


def disable_pairing_mode(completed: bool = False) -> None:
  if Params().get(BLUETOOTH_PAIRING_UNTIL_PARAM) is not None:
    announce('success' if completed else 'failed')
  Params().remove(BLUETOOTH_PAIRING_UNTIL_PARAM)


def pairing_mode_active(ignition: bool | None = None, *, check_ignition: bool = True) -> bool:
  state = ignition_state() if check_ignition else ignition
  if state is not False:
    disable_pairing_mode()
    return False
  pairing_until = Params().get(BLUETOOTH_PAIRING_UNTIL_PARAM)
  active = isinstance(pairing_until, int) and pairing_until > time.monotonic()
  if not active and pairing_until is not None:
    disable_pairing_mode()
  return active
