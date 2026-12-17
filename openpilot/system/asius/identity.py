BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

IDENTITY_HASH_BYTES = 32
DONGLE_ID_LEN = 44


def base58_decode(value: str) -> int:
  decoded = 0
  for char in value:
    decoded *= 58
    decoded += BASE58.index(char)
  return decoded


def identity_to_bytes(value: str) -> bytes:
  if len(value) != DONGLE_ID_LEN or not all(char in BASE58 for char in value):
    raise ValueError("invalid identity")

  decoded = base58_decode(value)
  if decoded >= 1 << (IDENTITY_HASH_BYTES * 8):
    raise ValueError("invalid identity")
  return decoded.to_bytes(IDENTITY_HASH_BYTES, "big")


def is_identity(value: str | None) -> bool:
  if value is None:
    return False
  try:
    identity_to_bytes(value)
    return True
  except Exception:
    return False


def get_device_identity() -> str:
  # The VamOS agent holds the device key. The program never reads or creates one.
  from openpilot.system.asius.vamos import device_keys
  return device_keys().identity
