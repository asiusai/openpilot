"""X-Wing (draft-connolly-cfrg-xwing-kem-06 and later) provider adapter.

The construction and encodings are fixed by the X-Wing specification.
OpenSSL implements ML-KEM, X25519 and SHA3-256. No primitive is
implemented here. Known-answer tests use the specification's public vectors.
"""
import hashlib

from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

PUBLIC_BYTES = 1216
LABEL = bytes.fromhex("5c2e2f2f5e5c")


def _combine(pq: bytes, classical: bytes, ciphertext: bytes, public: bytes) -> bytes:
  return hashlib.sha3_256(pq + classical + ciphertext + public + LABEL).digest()


class PublicKey:
  def __init__(self, raw: bytes):
    if len(raw) != PUBLIC_BYTES:
      raise ValueError("Invalid X-Wing public key length")
    self._pq = mlkem.MLKEM768PublicKey.from_public_bytes(raw[:1184])
    self._classical = x25519.X25519PublicKey.from_public_bytes(raw[1184:])
    self._raw = raw

  def public_bytes_raw(self) -> bytes:
    return self._raw

  def encapsulate(self) -> tuple[bytes, bytes]:
    ephemeral = x25519.X25519PrivateKey.generate()
    ct_x = ephemeral.public_key().public_bytes_raw()
    ss_x = ephemeral.exchange(self._classical)
    ss_m, ct_m = self._pq.encapsulate()
    return _combine(ss_m, ss_x, ct_x, self._raw[1184:]), ct_m + ct_x
