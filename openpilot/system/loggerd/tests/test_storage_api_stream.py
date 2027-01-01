import hashlib
import io
import json
import unittest

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from openpilot.system.asius.session import b64 as b64url, unb64
from openpilot.system.loggerd.storage_api import (
  ENCRYPTION_MAGIC,
  PROTOCOL_VERSION,
  encrypt_object,
  encrypt_object_stream,
  encrypted_header_key_id,
  initial_state,
  mark_active_key_used,
  prune_unused_keys,
  update_state,
)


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

  def test_unused_active_key_is_replaced_in_place_on_reader_removal(self):
    r1 = {"publicKey": "peer1", "storagePublicKey": "sk1"}
    r2 = {"publicKey": "peer2", "storagePublicKey": "sk2"}
    state = initial_state([r1, r2], ["peer1", "peer2"])
    first_id = state["activeKey"]
    self.assertEqual(len(state["keys"]), 1)

    # Removing a reader before any recording uses first_id replaces first_id in place.
    rotated = update_state(state, [r1], ["peer1"])
    second_id = rotated["activeKey"]
    self.assertNotEqual(second_id, first_id)
    self.assertEqual(len(rotated["keys"]), 1)

    # Once second_id encrypts data, removing another reader preserves second_id and appends a new key.
    self.assertTrue(mark_active_key_used(rotated))
    self.assertFalse(mark_active_key_used(rotated))
    rotated2 = update_state(rotated, [], [])
    self.assertEqual(len(rotated2["keys"]), 2)
    self.assertEqual(rotated2["keys"][0]["id"], second_id)
    self.assertNotEqual(rotated2["activeKey"], second_id)

  def test_prune_unused_keys_and_encrypted_header_key_id(self):
    enc = b64url(encrypt_object("owner", "recordings/r1/summary.json", b"{}", {
      "activeKey": "k_used_hdr",
      "keys": [{"id": "k_used_hdr", "key": b64url(b"k" * 32)}],
    }))
    self.assertEqual(encrypted_header_key_id(enc), "k_used_hdr")
    self.assertIsNone(encrypted_header_key_id("not-valid"))

    state = {
      "activeKey": "k_active",
      "keys": [
        {"id": "k_used_ts", "createdAt": 1_000_000, "key": "a"},
        {"id": "k_dead_1", "createdAt": 2_000_000, "key": "b"},
        {"id": "k_dead_2", "createdAt": 2_005_000, "key": "c"},
        {"id": "k_used_hdr", "createdAt": 3_000_000, "key": "d"},
        {"id": "k_active", "createdAt": 4_000_000, "key": "e"},
      ],
    }
    pruned = prune_unused_keys(
      state,
      activity_timestamps=[1_100_000],
      used_key_ids={"k_used_hdr"},
      margin_ms=60_000,
    )
    self.assertTrue(pruned)
    self.assertEqual([k["id"] for k in state["keys"]], ["k_used_ts", "k_used_hdr", "k_active"])
    # Second pass finds nothing more to prune.
    self.assertFalse(prune_unused_keys(state, activity_timestamps=[1_100_000], used_key_ids={"k_used_hdr"}, margin_ms=60_000))
