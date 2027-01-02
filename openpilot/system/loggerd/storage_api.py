from __future__ import annotations

import json
import hashlib
import os
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import requests
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import mldsa
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from openpilot.system.loggerd.storage_upload_queue import ProgressReader
from openpilot.system.asius.vamos import DeviceKeys, decode_storage_public_key, wall_time
from openpilot.system.asius.session import b64 as b64url, canonical, unb64

# Storage protocol version (documents, media, key grants). Registry: VamOS docs/vamosd.md.
PROTOCOL_VERSION = 2
GRANT_ALGORITHM = "XWING-HKDF-SHA384-A256GCM"
ENCRYPTION_MAGIC = b"ASIUSDATA2\n"
# Readable request value and object metadata for routes uploaded without client-side encryption.
NO_ENCRYPTION = "none"


def can_wrap_for(reader: dict[str, str]) -> bool:
  try:
    # Parsing X25519 bytes alone does not reject low-order public keys.
    decode_storage_public_key(reader['storagePublicKey']).encapsulate()
    return True
  except (KeyError, TypeError, ValueError):
    return False


def wrap_folder_key(owner: str, key_id: str, recipient: dict[str, str], folder_key: bytes) -> dict[str, Any]:
  shared, ciphertext = decode_storage_public_key(recipient['storagePublicKey']).encapsulate()
  iv = os.urandom(12)
  aad = {"v": PROTOCOL_VERSION, "alg": GRANT_ALGORITHM, "from": owner, "to": recipient['publicKey'], "owner": owner,
         "keyId": key_id, "kem": b64url(ciphertext), "iv": b64url(iv)}
  wrap_key = HKDF(algorithm=hashes.SHA384(), length=32, salt=f"asius-data-access-xwing-v1:{owner}:{key_id}".encode(),
                  info=f"{owner}:{recipient['publicKey']}".encode()).derive(shared)
  ciphertext = AESGCM(wrap_key).encrypt(iv, folder_key, canonical(aad))
  return {key: value for key, value in aad.items() if key != "owner"} | {"ciphertext": b64url(ciphertext)}


def access_document(signer: DeviceKeys, state: dict[str, Any], readers: list[dict[str, str]]) -> dict[str, Any]:
  owner = signer.identity
  device = {"publicKey": owner, "storagePublicKey": signer.storage_key}
  recipients = list({reader["publicKey"]: reader for reader in [*readers, device]}.values())
  keys = []
  for entry in state["keys"]:
    raw_key = unb64(entry["key"])
    keys.append({
      "id": entry["id"],
      "createdAt": entry["createdAt"],
      "grants": [wrap_folder_key(owner, entry["id"], recipient, raw_key) for recipient in recipients],
    })
  unsigned = {
    "v": PROTOCOL_VERSION,
    "owner": owner,
    "signingKey": signer.signing_key,
    "version": state["version"],
    "updatedAt": int(wall_time() * 1000),
    "activeKey": state["activeKey"],
    "authorizedApps": state.get("authorizedApps", []),
    "keys": keys,
  }
  return unsigned | {"signature": signer.sign_storage("storage-access", unsigned)}


def recover_state(signer: DeviceKeys, document: dict[str, Any], readers: list[dict[str, str]],
                  authorized_apps: list[str] | None = None) -> dict[str, Any]:
  owner = signer.identity
  if document.get("v") != PROTOCOL_VERSION or document.get("owner") != owner or document.get("signingKey") != signer.signing_key:
    raise ValueError("access document owner mismatch")
  unsigned = {key: value for key, value in document.items() if key != "signature"}
  mldsa.MLDSA65PublicKey.from_public_bytes(unb64(signer.signing_key)).verify(unb64(document["signature"]), canonical(unsigned))
  recovered = []
  previous_active_recipients: set[str] = set()
  for entry in document["keys"]:
    if entry["id"] == document["activeKey"]:
      previous_active_recipients = {grant["to"] for grant in entry["grants"] if grant.get("to") != owner}
    grant = next(grant for grant in entry["grants"] if grant["to"] == owner)
    if grant.get('v') != PROTOCOL_VERSION or grant.get('alg') != GRANT_ALGORITHM or grant.get('from') != owner or grant.get('keyId') != entry['id']:
      raise ValueError('Invalid recording grant')
    folder_key = signer.unwrap_recording_key(entry['id'], grant)
    recovered.append({"id": entry["id"], "createdAt": entry["createdAt"], "key": b64url(folder_key)})
  active_key = document["activeKey"]
  current_recipients = {reader["publicKey"] for reader in readers}
  if previous_active_recipients - current_recipients or active_key not in {entry["id"] for entry in recovered}:
    active_key = f"k_{b64url(os.urandom(18))}"
    recovered.append({"id": active_key, "createdAt": int(wall_time() * 1000), "key": b64url(os.urandom(32)), "used": False})
  return {"version": document["version"] + 1, "grantAlgorithm": GRANT_ALGORITHM, "activeKey": active_key, "readers": readers,
          "authorizedApps": sorted(set(authorized_apps or [])), "keys": recovered}


def initial_state(readers: list[dict[str, str]], authorized_apps: list[str] | None = None) -> dict[str, Any]:
  key_id = f"k_{b64url(os.urandom(18))}"
  return {
    "version": 1,
    "grantAlgorithm": GRANT_ALGORITHM,
    "activeKey": key_id,
    "readers": readers,
    "authorizedApps": sorted(set(authorized_apps or [])),
    "keys": [{"id": key_id, "createdAt": int(wall_time() * 1000), "key": b64url(os.urandom(32)), "used": False}],
  }


def mark_active_key_used(state: dict[str, Any]) -> bool:
  """Mark the active folder key as used once it encrypts a summary or recording file."""
  active_id = state.get("activeKey")
  for entry in state.get("keys", []):
    if entry.get("id") == active_id:
      if entry.get("used", True) is False:
        entry["used"] = True
        return True
      return False
  return False


def encrypted_header_key_id(encoded: str | None) -> str | None:
  """Return the keyId from the unencrypted header prefix of an encrypted storage object."""
  if not encoded:
    return None
  try:
    raw = unb64(encoded)
    if not raw.startswith(ENCRYPTION_MAGIC):
      return None
    start = len(ENCRYPTION_MAGIC)
    header_len = int.from_bytes(raw[start:start + 4], "big")
    header = json.loads(raw[start + 4:start + 4 + header_len])
    key_id = header.get("keyId")
    return key_id if isinstance(key_id, str) else None
  except (ValueError, KeyError, TypeError):
    return None


def prune_unused_keys(state: dict[str, Any], activity_timestamps: list[int], *,
                      used_key_ids: set[str] | None = None, margin_ms: int = 300_000) -> bool:
  """Remove non-active historical keys that cannot have encrypted any remaining stored recording."""
  keys = state.get("keys", [])
  active_id = state.get("activeKey")
  referenced = used_key_ids or set()
  kept: list[dict[str, Any]] = []
  for idx, entry in enumerate(keys):
    kid = entry.get("id")
    if kid == active_id or kid in referenced:
      kept.append(entry)
      continue
    if entry.get("used") is False:
      continue
    # Only drop a historical key when a later key bounds its active lifetime monotonically
    # and no remaining summary or uploaded file timestamp overlaps that window (+-margin).
    if idx + 1 >= len(keys):
      kept.append(entry)
      continue
    created = entry.get("createdAt")
    next_created = keys[idx + 1].get("createdAt")
    if not isinstance(created, (int, float)) or not isinstance(next_created, (int, float)) or next_created < created:
      kept.append(entry)
      continue
    start_ms = created - margin_ms
    end_ms = next_created + margin_ms
    if any(start_ms <= ts <= end_ms for ts in activity_timestamps):
      kept.append(entry)
  if len(kept) == len(keys):
    return False
  state["keys"] = kept
  return True


def update_state(state: dict[str, Any], readers: list[dict[str, str]], authorized_apps: list[str] | None = None) -> dict[str, Any]:
  previous = {(reader["publicKey"], reader["storagePublicKey"]) for reader in state.get("readers", [])}
  current = {(reader["publicKey"], reader["storagePublicKey"]) for reader in readers}
  apps = sorted(set(authorized_apps or []))
  if previous == current and state.get("authorizedApps") == apps and state.get("grantAlgorithm") == GRANT_ALGORITHM:
    return state
  state = json.loads(json.dumps(state))
  state["version"] += 1
  state["grantAlgorithm"] = GRANT_ALGORITHM
  state["readers"] = readers
  state["authorizedApps"] = apps
  if previous - current:
    prev_active = state.get("activeKey")
    prev_entry = next((entry for entry in state["keys"] if entry.get("id") == prev_active), None)
    if prev_entry is not None and prev_entry.get("used") is False:
      state["keys"] = [entry for entry in state["keys"] if entry.get("id") != prev_active]
    key_id = f"k_{b64url(os.urandom(18))}"
    state["activeKey"] = key_id
    state["keys"].append({"id": key_id, "createdAt": int(wall_time() * 1000), "key": b64url(os.urandom(32)), "used": False})
  return state


def encrypt_object_parts(owner: str, path: str, plaintext: bytes, state: dict[str, Any]) -> tuple[bytes, bytes]:
  active = next(entry for entry in state["keys"] if entry["id"] == state["activeKey"])
  folder_key = unb64(active["key"])
  iv = os.urandom(12)
  header = {"v": PROTOCOL_VERSION, "alg": "HKDF-SHA256-A256GCM", "owner": owner, "path": path,
            "keyId": active["id"], "iv": b64url(iv), "plaintextLength": len(plaintext)}
  object_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=f"asius-data-object-v1:{owner}:{active['id']}".encode(), info=path.encode()).derive(folder_key)
  ciphertext = AESGCM(object_key).encrypt(iv, plaintext, canonical(header))
  encoded_header = json.dumps(header, separators=(",", ":")).encode()
  prefix = ENCRYPTION_MAGIC + len(encoded_header).to_bytes(4, "big") + encoded_header
  return prefix, ciphertext


def encrypt_object_stream(owner: str, path: str, source: BinaryIO, plaintext_length: int, state: dict[str, Any],
                          destination: BinaryIO) -> tuple[str, str, int]:
  """Encrypt to a bounded spool using the existing single AES-GCM object format."""
  active = next(entry for entry in state["keys"] if entry["id"] == state["activeKey"])
  folder_key = unb64(active["key"])
  iv = os.urandom(12)
  header = {"v": PROTOCOL_VERSION, "alg": "HKDF-SHA256-A256GCM", "owner": owner, "path": path,
            "keyId": active["id"], "iv": b64url(iv), "plaintextLength": plaintext_length}
  aad = canonical(header)
  object_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=f"asius-data-object-v1:{owner}:{active['id']}".encode(),
                    info=path.encode()).derive(folder_key)
  encoded_header = json.dumps(header, separators=(",", ":")).encode()
  prefix = ENCRYPTION_MAGIC + len(encoded_header).to_bytes(4, "big") + encoded_header
  source_hash = hashlib.sha256()
  object_hash = hashlib.sha256()
  destination.write(prefix)
  object_hash.update(prefix)
  encryptor = Cipher(algorithms.AES(object_key), modes.GCM(iv)).encryptor()
  encryptor.authenticate_additional_data(aad)
  remaining = plaintext_length
  while remaining:
    chunk = source.read(min(1 << 20, remaining))
    if not chunk:
      raise ValueError("source ended before its declared length")
    remaining -= len(chunk)
    source_hash.update(chunk)
    encrypted = encryptor.update(chunk)
    destination.write(encrypted)
    object_hash.update(encrypted)
  if source.read(1):
    raise ValueError("source exceeds its declared length")
  tail = encryptor.finalize() + encryptor.tag
  destination.write(tail)
  object_hash.update(tail)
  return b64url(source_hash.digest()), b64url(object_hash.digest()), len(prefix) + plaintext_length + len(tail)


def encrypt_object(owner: str, path: str, plaintext: bytes, state: dict[str, Any]) -> bytes:
  prefix, ciphertext = encrypt_object_parts(owner, path, plaintext, state)
  return prefix + ciphertext


class StorageError(requests.HTTPError):
  """A failed storage request. `code` is the Asius error code (api/schema/errors.ts); clients match only the code."""

  def __init__(self, response: requests.Response):
    try:
      error = response.json()["error"]
      self.code, self.etag = str(error["code"]), error.get("etag")
    except (ValueError, KeyError, TypeError):
      self.code, self.etag = "internal", None
    super().__init__(f"Storage request failed: {self.code}", response=response)


class StorageApiClient:
  def __init__(self, base_url: str, keys: DeviceKeys):
    self.base_url = base_url.rstrip("/")
    self.keys = keys
    self.owner = keys.identity
    self.session = requests.Session()

  def request(self, method: str, path: str, body: Any = None) -> requests.Response:
    encoded = b"" if body is None else canonical(body)
    url = self.base_url + path
    headers = {"Authorization": self.keys.authorization(method, url, encoded), **({"Content-Type": "application/json"} if encoded else {})}
    response = self.session.request(method, url, data=encoded or None, headers=headers, timeout=30, allow_redirects=False)
    if not response.ok:
      raise StorageError(response)
    return response

  def put_access(self, document: dict[str, Any]) -> None:
    self.request("PUT", f"/v1/{self.owner}/access", document)

  def get_access(self) -> dict[str, Any]:
    return self.request("GET", f"/v1/{self.owner}/access").json()

  def register_upload(self, path: str, *, content_type: str, content_length: int, plaintext_length: int,
                      checksum: str, source_checksum: str | None = None, encryption: bool = True) -> dict[str, Any]:
    request_path = f"/v1/{self.owner}/uploads/presign"
    body = {
      "path": path,
      "contentType": content_type,
      "contentLength": content_length,
      "plaintextLength": plaintext_length,
      **({"sourceSha256": source_checksum} if source_checksum else {}),
      "checksumSha256": checksum,
      **({} if encryption else {"encryption": NO_ENCRYPTION}),
    }
    return self.request("POST", request_path, body).json()

  def complete_upload(self, path: str, checksum: str) -> requests.Response:
    return self.request("POST", f"/v1/{self.owner}/uploads/complete", {"path": path, "checksumSha256": checksum})

  def upload(self, path: str, source: BinaryIO, content_length: int, checksum: str, *, content_type: str = "application/octet-stream",
             plaintext_length: int, source_checksum: str | None = None, encryption: bool = True) -> requests.Response:
    """Upload object bytes from source. With encryption off, the bytes are the plain device file."""
    signed = self.register_upload(path, content_type=content_type, content_length=content_length, plaintext_length=plaintext_length,
                                  checksum=checksum, source_checksum=source_checksum, encryption=encryption)
    if signed.get("uploaded"):
      response = requests.Response()
      response.status_code = 200
      response.request = requests.PreparedRequest()
      response.request.prepare_headers({})
      return response
    upload_url = signed.get("url")
    expected_scheme = "https" if urlsplit(self.base_url).scheme == "https" else None
    if not isinstance(upload_url, str):
      raise RuntimeError("Storage server returned an invalid upload URL")
    parsed_upload = urlsplit(upload_url)
    if not parsed_upload.hostname or (
      expected_scheme is not None and parsed_upload.scheme != expected_scheme
    ) or parsed_upload.scheme not in ("http", "https"):
      raise RuntimeError("Storage server returned an invalid upload URL")
    stream = ProgressReader(source, path, content_length)
    response = self.session.put(upload_url, data=stream, headers=signed["headers"], timeout=120, allow_redirects=False)
    if not response.ok:
      raise StorageError(response)
    # Self-hosted storage answers 204, S3 answers 200. The uploader counts only 200 as success.
    response.status_code = 200
    self.complete_upload(path, checksum)
    stream.complete()
    return response
