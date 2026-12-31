import hashlib
import io
import json
import unittest

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from openpilot.system.asius.session import b64 as b64url, unb64
from openpilot.system.loggerd.storage_api import ENCRYPTION_MAGIC, PROTOCOL_VERSION, encrypt_object_stream


class _BoundedReader(io.BytesIO):
  def read(self, size=-1):
    assert 0 <= size <= 1 << 20
    return super().read(size)


class TestStreamingObjectEncryption(unittest.TestCase):
  def test_streaming_object_encryption_keeps_existing_format(self):
    owner = "owner"
    path = "recordings/route/files/0/rlog"
    plaintext = bytes(range(251)) * 9000
    key_id = "k_test"
    state = {"activeKey": key_id, "keys": [{"id": key_id, "key": b64url(b"k" * 32)}]}
    destination = io.BytesIO()

    source_checksum, object_checksum, total_size = encrypt_object_stream(
      owner, path, _BoundedReader(plaintext), len(plaintext), state, destination,
    )

    payload = destination.getvalue()
    self.assertEqual(total_size, len(payload))
    self.assertEqual(b64url(hashlib.sha256(plaintext).digest()), source_checksum)
    self.assertEqual(b64url(hashlib.sha256(payload).digest()), object_checksum)
    self.assertTrue(payload.startswith(ENCRYPTION_MAGIC))
    header_length = int.from_bytes(payload[len(ENCRYPTION_MAGIC):len(ENCRYPTION_MAGIC) + 4], "big")
    header_start = len(ENCRYPTION_MAGIC) + 4
    header_end = header_start + header_length
    header = json.loads(payload[header_start:header_end])
    self.assertEqual(header["v"], PROTOCOL_VERSION)
    self.assertEqual(header["plaintextLength"], len(plaintext))
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=f"asius-data-object-v1:{owner}:{key_id}".encode(),
               info=path.encode()).derive(b"k" * 32)
    aad = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    decrypted = AESGCM(key).decrypt(unb64(header["iv"]), payload[header_end:], aad)
    # canonical() sorts keys and uses compact separators, matching the authenticated header.
    self.assertEqual(decrypted, plaintext)
