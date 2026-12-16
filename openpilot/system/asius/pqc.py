"""Asius post-quantum identities and persistent root-secret format.

The root recovers permanent signing and storage keys. VamOS creates the root secret.
"""

import hashlib
import hmac
from dataclasses import dataclass, field
from functools import cached_property

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import mldsa
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from openpilot.system.asius import xwing

ROOT_BYTES = 64
ROOT_MAGIC = b"ASIUSID\x01"
ROOT_FILE_BYTES = len(ROOT_MAGIC) + ROOT_BYTES + 32
SIGNING_PUBLIC_BYTES = 1952
IDENTITY_CONTEXT = b"asius-identity-v1\x00ML-DSA-65\x00"
ROOT_SALT = b"asius-root-keys-v1"
SIGNING_CONTEXT = b"identity:ML-DSA-65"
STORAGE_CONTEXT = b"recording:X-Wing"
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def base58_encode(value: int) -> str:
  if value == 0:
    return BASE58[0]

  out = []
  while value:
    value, rem = divmod(value, 58)
    out.append(BASE58[rem])
  return "".join(reversed(out))


def identity_from_public(public: bytes) -> str:
  if len(public) != SIGNING_PUBLIC_BYTES:
    raise ValueError("Invalid ML-DSA-65 public key length")
  # Parse through the maintained provider before accepting an identity key.
  mldsa.MLDSA65PublicKey.from_public_bytes(public)
  return base58_encode(int.from_bytes(hashlib.sha256(IDENTITY_CONTEXT + public).digest(), "big")).rjust(44, BASE58[0])


@dataclass(frozen=True)
class RootIdentity:
  seed: bytes = field(repr=False)

  def __post_init__(self):
    if not isinstance(self.seed, bytes) or len(self.seed) != ROOT_BYTES:
      raise ValueError("Identity requires a 64-byte root secret")

  @classmethod
  def from_file_bytes(cls, data: bytes) -> "RootIdentity":
    if len(data) != ROOT_FILE_BYTES or not data.startswith(ROOT_MAGIC):
      raise ValueError("Invalid identity file format")
    body, checksum = data[:-32], data[-32:]
    if not hmac.compare_digest(hashlib.sha256(body).digest(), checksum):
      raise ValueError("Identity file checksum mismatch")
    return cls(body[len(ROOT_MAGIC):])

  def derive(self, context: bytes, length: int) -> bytes:
    return HKDF(hashes.SHA384(), length, ROOT_SALT, context).derive(self.seed)

  def signing_key(self) -> mldsa.MLDSA65PrivateKey:
    return self._signing_key

  @cached_property
  def _signing_key(self) -> mldsa.MLDSA65PrivateKey:
    return mldsa.MLDSA65PrivateKey.from_seed_bytes(self.derive(SIGNING_CONTEXT, 32))

  def storage_key(self) -> xwing.PrivateKey:
    return self._storage_key

  @cached_property
  def _storage_key(self) -> xwing.PrivateKey:
    return xwing.PrivateKey(self.derive(STORAGE_CONTEXT, 32))

  def sign(self, message: bytes) -> bytes:
    return self.signing_key().sign(message)

  def public_key(self) -> mldsa.MLDSA65PublicKey:
    return self.signing_key().public_key()

  def identity(self) -> str:
    return identity_from_public(self.signing_key().public_key().public_bytes_raw())
