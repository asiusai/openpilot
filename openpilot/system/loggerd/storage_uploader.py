from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import random
import tempfile
from urllib.parse import quote
import threading
import time
from collections.abc import Iterator
from typing import Any, BinaryIO, cast

import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import get_upload_stream
from openpilot.system.asius.identity import is_identity
from openpilot.system.asius.vamos import device_keys
from openpilot.system.asius.vamos import load_authorized_apps
from openpilot.system.asius.service_hosts import service_host
from openpilot.system.asius.session import unb64
from openpilot.system.loggerd.storage_api import (
  StorageApiClient,
  StorageError,
  access_document,
  b64url,
  can_wrap_for,
  encrypt_object,
  encrypt_object_stream,
  encrypted_header_key_id,
  initial_state,
  mark_active_key_used,
  prune_unused_keys,
  recover_state,
  update_state,
)
from openpilot.system.loggerd.storage_media import InvalidRecordingError, derive_cenc_key, open_packaged_mp4
from openpilot.system.loggerd.storage_upload_queue import (
  AUTO_UPLOAD_FILES, REQUEST_ATTR_NAME, REQUEST_STAMP_PATH, ROUTE_FILES, ROUTE_SEGMENT_RE, attribute_set,
  clear_failure, publish_error, record_failure, upload_failure,
)
from openpilot.system.loggerd.route_summary import summary_path, storage_path, save_json
from openpilot.system.loggerd.uploader import (
  UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE, NetworkType, Uploader, allow_sleep, force_wifi, listdir_by_creation,
)
from openpilot.system.loggerd.xattr_cache import getxattr

STATE_PARAM = "StorageUploadState"
ENCRYPTION_PARAM = "StorageEncryption"
CENC_FILES = {"qcamera.mp4", "fcamera.mp4", "ecamera.mp4", "dcamera.mp4"}
# Storage error codes that pause uploads (api/schema/errors.ts) and the message the app shows.
PAUSE_ERRORS = {
  "registration_required": "Enable Asius services in the app to upload recordings.",
  "uploads_blocked": "Asius blocked new uploads from this device. Your recordings stay available.",
  "storage_full": "Storage is full. Delete old routes or stop preserving routes.",
}


def object_path(key: str) -> str:
  """The storage path of a segment file: recordings/<route>/files/<segment>/<name>."""
  folder, name = key.split("/", 1)
  route, segment = folder.rsplit("--", 1)
  return f"recordings/{route}/files/{segment}/{name}"


class StorageUploader(Uploader):
  def __init__(self, dongle_id: str, root: str):
    self.keys = device_keys()
    self.owner = self.keys.identity
    if dongle_id != self.owner:
      raise ValueError("DongleId does not match the device identity")

    super().__init__(dongle_id, root)
    self.immediate_priority = {"qlog": 0, "qlog.zst": 0, "qcamera.mp4": 1}
    storage_host = service_host(self.params.get("StorageHost", return_default=True) or "", "https")
    if not storage_host:
      raise RuntimeError("Storage host is not configured")
    self.client = StorageApiClient(storage_host, self.keys)
    self.retry_after: dict[str, float] = {}
    self.policy_retry_after = 0.0
    self._synced_summaries: dict[str, tuple[int, int, int, int]] = {}
    self._summaries_dir_mtime: int | None = None
    self._access_cache: tuple[Any, dict] | None = None
    self._compacted_keys_sig: tuple[str, ...] | None = None
    self._empty_queue_cache: tuple[tuple[int | None, int | None, tuple[int, int] | None], float] | None = None
    self._last_scan_had_locked = False
    self._route_encrypted: dict[str, bool] = {}

  def defer_storage_policy(self, error: Exception, path: str = "") -> None:
    if not isinstance(error, StorageError) or error.code not in PAUSE_ERRORS:
      return
    # Keep requests queued. Recheck after a bounded delay so support approval or
    # deleting recordings resumes uploads without marking any file as complete.
    self.policy_retry_after = time.monotonic() + 60
    publish_error(path, PAUSE_ERRORS[error.code])

  def list_upload_files(self, metered: bool) -> Iterator[tuple[str, str, str]]:
    # Preview and qlog are automatic on network connections. Viewing a route
    # does not request any other files, even on an unmetered connection.
    self._last_scan_had_locked = False
    deleted_routes: dict[str, bool] = {}
    for folder in listdir_by_creation(self.root):
      if not ROUTE_SEGMENT_RE.fullmatch(folder):
        continue
      path = os.path.join(self.root, folder)
      if os.path.islink(path):
        continue
      route_id = folder.rsplit("--", 1)[0]
      deleted = deleted_routes.get(route_id)
      if deleted is None:
        deleted = deleted_routes[route_id] = summary_path(self.root, route_id).with_suffix(".deleted").exists()
      if deleted:
        continue
      try:
        entries = list(os.scandir(path))
      except OSError:
        continue
      if any(entry.name.endswith(".lock") for entry in entries):
        self._last_scan_had_locked = True
        continue
      entries.sort(key=lambda e: self.immediate_priority.get(e.name, 1000))
      for entry in entries:
        name = entry.name
        if name not in ROUTE_FILES:
          continue
        try:
          if entry.is_symlink():
            continue
        except OSError:
          continue
        filename = entry.path
        key = os.path.join(folder, name)
        try:
          if getxattr(filename, UPLOAD_ATTR_NAME) == UPLOAD_ATTR_VALUE:
            continue
          if name in AUTO_UPLOAD_FILES or attribute_set(filename, REQUEST_ATTR_NAME):
            yield name, key, filename
        except OSError:
          continue

  def route_encrypted(self, route_id: str) -> bool:
    """Return the route encryption mode. The first summary upload fixes it with the local route state."""
    if route_id in self._route_encrypted:
      return self._route_encrypted[route_id]
    path = summary_path(self.root, route_id).with_suffix('.encryption')
    if path.exists():
      encrypted = json.loads(path.read_text()).get('encrypted')
      if not isinstance(encrypted, bool):
        raise ValueError("Invalid route encryption state")
      self._route_encrypted[route_id] = encrypted
      return encrypted
    encrypted = self.params.get(ENCRYPTION_PARAM, return_default=True) is not False
    save_json(path, {'encrypted': encrypted})
    self._route_encrypted[route_id] = encrypted
    return encrypted

  def sync_summary(self, route_id):
    path = summary_path(self.root, route_id)
    if not path.exists():
      raise RuntimeError("Waiting for local route summary")
    marker = path.with_suffix('.uploaded')
    p_stat = path.stat()
    if marker.exists():
      m_stat = marker.stat()
      sig = (p_stat.st_mtime_ns, p_stat.st_size, m_stat.st_mtime_ns, m_stat.st_size)
      if self._synced_summaries.get(route_id) == sig:
        return
    content = path.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    saved = json.loads(marker.read_text()) if marker.exists() else {}
    if saved.get('fingerprint') == fingerprint:
      m_stat = marker.stat()
      self._synced_summaries[route_id] = (p_stat.st_mtime_ns, p_stat.st_size, m_stat.st_mtime_ns, m_stat.st_size)
      return
    etag = {'etag': saved['etag']} if saved.get('etag') else {}
    state = self.sync_access()
    if self.route_encrypted(route_id):
      self._mark_active_key_used(state)
      body = {'encrypted': b64url(encrypt_object(self.owner, storage_path(route_id), content, state)), **etag}
    else:
      body = {'summary': json.loads(content), **etag}
    for attempt in range(2):
      try:
        response = self.client.request('PUT', f'/v1/{self.owner}/recordings/{route_id}', body)
        break
      except StorageError as error:
        if error.code == 'recording_deleted':
          path.with_suffix('.deleted').touch()
          return
        if error.code == 'encryption_mismatch' and 'summary' in body and attempt == 0:
          # Storage already has this recording encrypted. Keep encryption; never downgrade a stored recording.
          save_json(path.with_suffix('.encryption'), {'encrypted': True})
          self._route_encrypted[route_id] = True
          sync_state = self.sync_access()
          self._mark_active_key_used(sync_state)
          body = {'encrypted': b64url(encrypt_object(self.owner, storage_path(route_id), content, sync_state)), **etag}
          continue
        if error.code == 'precondition_failed' and error.etag:
          save_json(marker, {'etag': error.etag})
          if attempt == 0:
            body['etag'] = error.etag
            continue
        raise
    save_json(marker, {'fingerprint':fingerprint, 'etag':response.json()['etag']})
    m_stat = marker.stat()
    self._synced_summaries[route_id] = (p_stat.st_mtime_ns, p_stat.st_size, m_stat.st_mtime_ns, m_stat.st_size)

  def sync_summaries(self):
    summaries_dir = Path(self.root) / '.summaries'
    try:
      mtime = summaries_dir.stat().st_mtime_ns
    except OSError:
      self._summaries_dir_mtime = None
      return
    if mtime == self._summaries_dir_mtime:
      return
    for path in sorted(summaries_dir.glob('*.json')):
      if path.with_suffix('.deleted').exists():
        continue
      self.sync_summary(path.stem)
    # Record mtime only after all summaries succeed so transient errors retry on the next pass.
    try:
      self._summaries_dir_mtime = summaries_dir.stat().st_mtime_ns
    except OSError:
      self._summaries_dir_mtime = None

  def _queue_watch_sig(self) -> tuple[int | None, int | None, tuple[int, int] | None]:
    def _mtime(p: str | Path) -> int | None:
      try:
        return os.stat(p).st_mtime_ns
      except OSError:
        return None
    try:
      st = os.stat(REQUEST_STAMP_PATH)
      stamp = (st.st_ino, st.st_mtime_ns)
    except OSError:
      stamp = None
    return (_mtime(self.root), _mtime(os.path.join(self.root, ".summaries")), stamp)

  def next_file_to_upload(self, metered: bool) -> tuple[str, str, str] | None:
    now = time.monotonic()
    sig = self._queue_watch_sig()
    if self._empty_queue_cache is not None and self._empty_queue_cache[0] == sig and now < self._empty_queue_cache[1]:
      return None

    automatic = None
    has_summary: dict[str, bool] = {}
    deferred = False
    for item in self.list_upload_files(metered):
      route_id = item[1].split("/", 1)[0].rsplit("--", 1)[0]
      ready = has_summary.get(route_id)
      if ready is None:
        ready = has_summary[route_id] = summary_path(self.root, route_id).exists()
      if not ready:
        deferred = True
        continue
      failure = upload_failure(item[2])
      if failure and (failure.get("permanent") or self.retry_after.get(item[2], 0) > now):
        if not failure.get("permanent"):
          deferred = True
        continue
      # Non-auto files are only yielded by list_upload_files when REQUEST_ATTR_NAME is set.
      if item[0] not in AUTO_UPLOAD_FILES:
        self._empty_queue_cache = None
        return item
      try:
        if attribute_set(item[2], REQUEST_ATTR_NAME):
          self._empty_queue_cache = None
          return item
      except FileNotFoundError:
        continue
      if automatic is None:
        automatic = item
    if automatic is not None:
      self._empty_queue_cache = None
    elif not self._last_scan_had_locked and not deferred:
      self._empty_queue_cache = (sig, now + 30.0)
    else:
      self._empty_queue_cache = None
    return automatic

  def _mark_active_key_used(self, state: dict) -> None:
    if mark_active_key_used(state):
      self.params.put(STATE_PARAM, state, block=True)
      self._access_cache = None

  def _collect_storage_key_activity(self) -> tuple[list[int], set[str]]:
    timestamps: list[int] = []
    used_key_ids: set[str] = set()
    cursor: str | None = None
    recordings: list[dict[str, Any]] = []
    while True:
      suffix = f"?cursor={quote(cursor, safe='')}" if cursor else ""
      page = self.client.request("GET", f"/v1/{self.owner}/recordings{suffix}").json()
      recordings.extend(page.get("recordings", []))
      cursor = page.get("cursor")
      if not cursor:
        break
    for rec in recordings:
      if rec.get("deleted") or rec.get("expired"):
        continue
      for field in ("createdAt", "updatedAt"):
        val = rec.get(field)
        if isinstance(val, (int, float)):
          timestamps.append(int(val))
      rid = rec.get("recordingId")
      if not isinstance(rid, str):
        continue
      detail = self.client.request("GET", f"/v1/{self.owner}/recordings/{rid}").json()
      kid = encrypted_header_key_id(detail.get("encryptedSummary"))
      if kid:
        used_key_ids.add(kid)
      file_cursor: str | None = None
      while True:
        suffix = f"?cursor={quote(file_cursor, safe='')}" if file_cursor else ""
        files_page = self.client.request("GET", f"/v1/{self.owner}/recordings/{rid}/files{suffix}").json()
        for item in files_page.get("files", []):
          uploaded_at = item.get("uploadedAt")
          if isinstance(uploaded_at, (int, float)):
            timestamps.append(int(uploaded_at))
        file_cursor = files_page.get("cursor")
        if not file_cursor:
          break
    return timestamps, used_key_ids

  def _compact_unused_keys(self, state: dict) -> bool:
    keys_sig = tuple(str(k.get("id")) for k in state.get("keys", []))
    if keys_sig == self._compacted_keys_sig:
      return False
    timestamps, used_key_ids = self._collect_storage_key_activity()
    before = len(state.get("keys", []))
    pruned = prune_unused_keys(state, timestamps, used_key_ids=used_key_ids)
    self._compacted_keys_sig = tuple(str(k.get("id")) for k in state.get("keys", []))
    if pruned:
      if state.get("publishedVersion") == state.get("version"):
        state["version"] += 1
      cloudlog.event("storage_access_keys_compacted", before=before, after=len(state["keys"]))
    return pruned

  def _put_access_with_compaction(self, state: dict, readers: list[dict[str, Any]]) -> None:
    try:
      self.client.put_access(access_document(self.keys, state, readers))
    except Exception as error:
      too_large = (isinstance(error, StorageError) and error.code == "payload_too_large") or "too large" in str(error).lower()
      if not too_large or not self._compact_unused_keys(state):
        raise
      self.client.put_access(access_document(self.keys, state, readers))

  def sync_access(self) -> dict:
    # Peers with storage permission read recordings; peers with both storage and write may manage/publish them.
    apps = load_authorized_apps()
    raw_peers = tuple(
      (key, app.get("storagePublicKey"), bool((app.get("permissions") or {}).get("write")))
      for key, app in sorted(apps.items())
      if (app.get("permissions") or {}).get("storage")
    )
    state_stat: tuple[int, int, int] | None = None
    try:
      st = os.stat(self.params.get_param_path(STATE_PARAM))
      state_stat = (st.st_ino, st.st_mtime_ns, st.st_size)
    except (AttributeError, OSError, TypeError):
      state_stat = None
    cache_key = (raw_peers, state_stat, self.client.base_url)
    if state_stat is not None and self._access_cache is not None and self._access_cache[0] == cache_key:
      return self._access_cache[1]

    readers: list[dict[str, Any]] = []
    authorized_apps: list[str] = []
    for key, storage_key, can_write in raw_peers:
      reader: dict[str, Any] = {"publicKey": key, "storagePublicKey": storage_key}
      if not is_identity(key) or not can_wrap_for(reader):
        raise ValueError("Authorized app has no valid recording public key")
      readers.append(reader)
      if can_write:
        authorized_apps.append(key)
    state = self.params.get(STATE_PARAM)
    state = initial_state(readers, authorized_apps) if not isinstance(state, dict) else update_state(state, readers, authorized_apps)
    # Compact accumulated historical keys once per keyset when many keys exist so access.json stays small.
    if len(state.get("keys", [])) > 10 and tuple(str(k.get("id")) for k in state["keys"]) != self._compacted_keys_sig:
      state = json.loads(json.dumps(state))
      self._compact_unused_keys(state)
    if state.get("publishedVersion") == state["version"] and state.get("publishedHost") == self.client.base_url:
      if state_stat is not None:
        self._access_cache = (cache_key, state)
      return state

    try:
      self._put_access_with_compaction(state, readers)
    except StorageError as error:
      if error.code != "conflict":
        raise
      state = recover_state(self.keys, self.client.get_access(), readers, authorized_apps)
      self._put_access_with_compaction(state, readers)

    state["publishedVersion"] = state["version"]
    state["publishedHost"] = self.client.base_url
    self.params.put(STATE_PARAM, state, block=True)
    self._access_cache = None
    return state

  def do_upload(self, key: str, fn: str) -> requests.Response:
    try:
      response = self._upload_or_recover(key, fn)
      clear_failure(fn)
      return response
    except Exception as error:
      route = key.split("/", 1)[0].rsplit("--", 1)[0]
      self.defer_storage_policy(error, object_path(key))
      if isinstance(error, StorageError) and error.code == "recording_deleted":
        summary_path(self.root, route).with_suffix(".deleted").touch()
      record_failure(fn, isinstance(error, InvalidRecordingError))
      self.retry_after[fn] = time.monotonic() + 60
      raise

  def _upload_or_recover(self, key: str, fn: str) -> requests.Response:
    try:
      return self._upload_recording(key, fn)
    except StorageError as error:
      if error.code != "conflict":
        raise
      # Ordinary uploads cannot replace recordings. A lost completion response (or a
      # missing local xattr) must not re-encrypt and overwrite an uploaded file.
      route_id = key.split("/", 1)[0].rsplit("--", 1)[0]
      files = []
      cursor = None
      while True:
        suffix = "?cursor=" + quote(cursor, safe="") if cursor else ""
        response = self.client.request("GET", f"/v1/{self.owner}/recordings/{route_id}/files{suffix}")
        page = response.json()
        files.extend(page.get("files", []))
        cursor = page.get("cursor")
        if not cursor:
          break
      stream, _ = get_upload_stream(fn, key.endswith(".zst") and not fn.endswith(".zst"))
      try:
        source_checksum = b64url(hashlib.file_digest(stream, "sha256").digest())
      finally:
        stream.close()
      path = object_path(key)
      for file in files:
        if file.get("path") == path and file.get("uploadedAt") and file.get("sourceSha256") == source_checksum:
          return self.client.complete_upload(path, file["checksumSha256"])
      raise

  def _upload_recording(self, key: str, fn: str) -> requests.Response:
    first_component = key.split("/", 1)[0]
    if not ROUTE_SEGMENT_RE.fullmatch(first_component):
      raise InvalidRecordingError("storage uploader only accepts route segments")
    route_id = first_component.rsplit("--", 1)[0]
    self.sync_summary(route_id)
    if summary_path(self.root, route_id).with_suffix(".deleted").exists():
      raise RuntimeError("Route is deleted")
    state = self.sync_access()
    path = object_path(key)
    # Plain routes skip client-side encryption. Storage access checks stay the same.
    active = next(entry for entry in state["keys"] if entry["id"] == state["activeKey"]) if self.route_encrypted(route_id) else None
    if active is not None:
      self._mark_active_key_used(state)
    key_id = active["id"] if active else None
    if os.path.basename(path) in CENC_FILES:
      cenc = derive_cenc_key(unb64(active["key"]), self.owner, active["id"], path) if active else None
      # Plain MP4s keep the signed seek index and fragment hashes. Samples stay unencrypted.
      with open_packaged_mp4(fn, cenc, self.owner, path, key_id, self.keys) as (source, media, checksum, source_checksum, total_size):
        response = self.client.upload(path, source, total_size, checksum, content_type="video/mp4",
                                      plaintext_length=media["plaintextLength"], source_checksum=source_checksum,
                                      encryption=active is not None)
      cloudlog.event("storage_upload_cenc" if active else "storage_upload_plain", key=key, path=path, fragments=len(media["fragments"]))
      return response

    stream, plaintext_length = get_upload_stream(fn, key.endswith(".zst") and not fn.endswith(".zst"))
    try:
      if active:
        with tempfile.SpooledTemporaryFile(max_size=1 << 20, mode="w+b") as source_stream:
          source_checksum, checksum, total_size = encrypt_object_stream(
            self.owner, path, cast(BinaryIO, stream), plaintext_length, state, cast(BinaryIO, source_stream),
          )
          source_stream.seek(0)
          response = self.client.upload(path, cast(BinaryIO, source_stream), total_size, checksum, plaintext_length=plaintext_length,
                                        source_checksum=source_checksum, encryption=True)
      else:
        source_checksum = b64url(hashlib.file_digest(stream, "sha256").digest())
        stream.seek(0)
        response = self.client.upload(path, cast(BinaryIO, stream), plaintext_length, source_checksum, plaintext_length=plaintext_length,
                                      source_checksum=source_checksum, encryption=False)
    finally:
      stream.close()
    cloudlog.event("storage_upload_encrypted" if active else "storage_upload_plain", key=key, path=path,
                   size=total_size if active else plaintext_length)
    return response


def main(exit_event: threading.Event | None = None) -> None:
  exit_event = exit_event or threading.Event()
  os.nice(19)
  try:
    set_core_affinity([0, 1, 2, 3])
  except Exception:
    cloudlog.exception("failed to set core affinity")

  params = Params()
  dongle_id = params.get("DongleId")

  sm = messaging.SubMaster(["deviceState"])
  sm.update(1000)
  uploader = StorageUploader(dongle_id, Paths.log_root())
  params_dir = params.get_param_path()
  storage_host_mtime: int | None = None
  host: str | None = None
  first_host_check = True
  backoff = 0.1
  while not exit_event.is_set():
    try:
      current_mtime = os.stat(params_dir).st_mtime_ns
    except OSError:
      current_mtime = None
    if first_host_check or current_mtime != storage_host_mtime:
      host = service_host(params.get("StorageHost", return_default=True) or "", "https")
      storage_host_mtime = current_mtime
      first_host_check = False
    if host and host != uploader.client.base_url:
      uploader = StorageUploader(dongle_id, Paths.log_root())
    sm.update(0)
    network_type = sm["deviceState"].networkType.raw if not force_wifi else NetworkType.wifi
    if network_type == NetworkType.none:
      if allow_sleep:
        exit_event.wait(5)
      continue

    if uploader.policy_retry_after > time.monotonic():
      exit_event.wait(min(5, uploader.policy_retry_after - time.monotonic()))
      continue
    try:
      uploader.sync_access()
      uploader.sync_summaries()
    except Exception as error:
      uploader.defer_storage_policy(error)
      cloudlog.exception("storage access sync failed")
      if allow_sleep:
        exit_event.wait(backoff + random.uniform(0, backoff))
      backoff = min(backoff * 2, 120)
      continue

    success = uploader.step(network_type, sm["deviceState"].networkMetered)
    if success is None:
      backoff = 5
    elif success:
      backoff = 0.1
    else:
      cloudlog.info("storage upload backoff %r", backoff)
      backoff = min(backoff * 2, 120)
    if allow_sleep:
      exit_event.wait(backoff + random.uniform(0, backoff))


if __name__ == "__main__":
  main()
