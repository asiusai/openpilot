from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from openpilot.system.asius.session import b64 as b64url
from openpilot.system.loggerd.storage_api import PROTOCOL_VERSION


class InvalidRecordingError(ValueError):
  """Raised when a local recording file is malformed or incomplete."""


COMMON_PSSH_SYSTEM_ID = bytes.fromhex("1077efecc0b24d02ace33c1e52e2fb4b")
CONTAINER_TYPES = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}
VIDEO_SAMPLE_TYPES = {b"avc1", b"avc3", b"hvc1", b"hev1"}
AUDIO_SAMPLE_TYPES = {b"mp4a"}


@dataclass(frozen=True)
class Box:
  start: int
  size: int
  type: bytes
  header_size: int

  @property
  def payload_start(self) -> int:
    return self.start + self.header_size

  @property
  def end(self) -> int:
    return self.start + self.size


@dataclass(frozen=True)
class Track:
  track_id: int
  sample_type: bytes
  codec: str
  nal_length_size: int | None
  nal_header_size: int | None
  timescale: int


@dataclass(frozen=True)
class Run:
  data_offset: int
  sample_sizes: tuple[int, ...]
  sample_durations: tuple[int, ...]


@dataclass(frozen=True)
class AuxiliaryInfo:
  entries: tuple[bytes, ...]
  subsamples: bool

  def boxes(self, offset: int) -> tuple[bytes, bytes, bytes]:
    sizes = bytes(len(entry) for entry in self.entries)
    saiz = make_box(b"saiz", b"\0\0\0\0" + b"\0" + struct.pack(">I", len(self.entries)) + sizes)
    saio = make_box(b"saio", b"\0\0\0\0" + struct.pack(">II", 1, offset))
    flags = 2 if self.subsamples else 0
    senc = make_box(b"senc", flags.to_bytes(4, "big") + struct.pack(">I", len(self.entries)) + b"".join(self.entries))
    return saiz, saio, senc

  @property
  def added_size(self) -> int:
    # saiz: 8 hdr + 4 fullbox + 1 default_info_size + 4 count + N sizes
    # saio: 8 hdr + 4 fullbox + 4 count + 4 offset = 20
    # senc: 8 hdr + 4 fullbox + 4 count + sum(entry lengths)
    return 17 + len(self.entries) + 20 + 16 + sum(len(entry) for entry in self.entries)


def read_boxes(data: bytes | bytearray, start: int, end: int, *, allow_truncated: bool = False) -> list[Box]:
  boxes: list[Box] = []
  cursor = start
  while cursor < end:
    if end - cursor < 8:
      if allow_truncated:
        break
      raise InvalidRecordingError("truncated MP4 box header")
    size = struct.unpack_from(">I", data, cursor)[0]
    header_size = 8
    if size == 1:
      if end - cursor < 16:
        if allow_truncated:
          break
        raise InvalidRecordingError("truncated extended MP4 box header")
      size = struct.unpack_from(">Q", data, cursor + 8)[0]
      header_size = 16
    elif size == 0:
      size = end - cursor
    if allow_truncated and size >= header_size and cursor + size > end:
      break
    if size < header_size or cursor + size > end:
      raise InvalidRecordingError("invalid MP4 box size")
    boxes.append(Box(cursor, size, bytes(data[cursor + 4:cursor + 8]), header_size))
    cursor += size
  if cursor != end and not allow_truncated:
    raise InvalidRecordingError("unaligned MP4 boxes")
  return boxes


def recording_boxes(data: bytes | bytearray) -> list[Box]:
  """Keep complete fragments after an interrupted recording, without changing it.

  Only the top-level tail may be incomplete. Nested metadata remains strict, and
  a moof is usable only with its complete mdat. Never serve partial frame bytes.
  """
  boxes = read_boxes(data, 0, len(data), allow_truncated=True)
  for index, box in enumerate(boxes):
    if box.type == b"moof" and (index + 1 == len(boxes) or boxes[index + 1].type != b"mdat"):
      return boxes[:index]
  return boxes


def make_box(box_type: bytes, payload: bytes) -> bytes:
  size = len(payload) + 8
  if len(box_type) != 4 or size >= 2**32:
    raise ValueError("unsupported MP4 box")
  return struct.pack(">I4s", size, box_type) + payload


def child(data: bytes | bytearray, parent: Box, box_type: bytes) -> Box:
  box = next((box for box in read_boxes(data, parent.payload_start, parent.end) if box.type == box_type), None)
  if box is None:
    raise InvalidRecordingError(f"MP4 is missing {box_type.decode()} metadata")
  return box


def descendant(data: bytes | bytearray, parent: Box, *types: bytes) -> Box:
  current = parent
  for box_type in types:
    current = child(data, current, box_type)
  return current


def sample_entries(data: bytes | bytearray, stsd: Box) -> list[Box]:
  if stsd.size < stsd.header_size + 8:
    raise InvalidRecordingError("invalid stsd box")
  entries = read_boxes(data, stsd.payload_start + 8, stsd.end)
  if len(entries) != _unpack_from(data, ">I", stsd.payload_start + 4, stsd.end)[0]:
    raise InvalidRecordingError("invalid stsd entry count")
  return entries


def _unpack_from(data: bytes | bytearray, fmt: str, offset: int, end: int) -> tuple:
  size = struct.calcsize(fmt)
  if offset < 0 or offset + size > end or end > len(data):
    raise InvalidRecordingError("truncated MP4 metadata")
  try:
    return struct.unpack_from(fmt, data, offset)
  except (struct.error, IndexError, ValueError) as error:
    raise InvalidRecordingError("invalid MP4 metadata") from error


def sample_entry_children(data: bytes | bytearray, entry: Box) -> list[Box]:
  if entry.type in VIDEO_SAMPLE_TYPES:
    children_start = entry.start + 86
  elif entry.type in AUDIO_SAMPLE_TYPES:
    children_start = entry.start + 36
  else:
    return []
  if children_start > entry.end:
    raise InvalidRecordingError("invalid sample entry")
  return read_boxes(data, children_start, entry.end)


def reverse_bits32(value: int) -> int:
  return int(f"{value:032b}"[::-1], 2)


def hevc_codec(config: bytes, sample_type: bytes) -> str:
  if len(config) < 23 or config[0] != 1:
    raise InvalidRecordingError("invalid hvcC configuration")
  profile_space = (config[1] >> 6) & 3
  profile_prefix = "" if profile_space == 0 else "ABC"[profile_space - 1]
  profile_idc = config[1] & 0x1f
  compatibility = reverse_bits32(int.from_bytes(config[2:6], "big"))
  tier = "H" if config[1] & 0x20 else "L"
  constraints = config[6:12].hex().upper().rstrip("0")
  if len(constraints) % 2:
    constraints += "0"
  suffix = f".{constraints}" if constraints else ""
  return f"{sample_type.decode()}.{profile_prefix}{profile_idc}.{compatibility:X}.{tier}{config[12]}{suffix}"


def parse_track(data: bytes | bytearray, trak: Box) -> Track | None:
  tkhd = child(data, trak, b"tkhd")
  if tkhd.payload_start >= tkhd.end:
    raise InvalidRecordingError("invalid tkhd box")
  version = data[tkhd.payload_start]
  track_id_offset = tkhd.payload_start + (20 if version == 1 else 12)
  track_id = _unpack_from(data, ">I", track_id_offset, tkhd.end)[0]
  mdhd = descendant(data, trak, b"mdia", b"mdhd")
  if mdhd.payload_start >= mdhd.end:
    raise InvalidRecordingError("invalid mdhd box")
  timescale_offset = mdhd.payload_start + (20 if data[mdhd.payload_start] == 1 else 12)
  timescale = _unpack_from(data, ">I", timescale_offset, mdhd.end)[0]
  if timescale <= 0:
    raise InvalidRecordingError("invalid media timescale")
  stsd = descendant(data, trak, b"mdia", b"minf", b"stbl", b"stsd")
  entries = sample_entries(data, stsd)
  if len(entries) != 1:
    raise InvalidRecordingError("CENC packaging requires one sample description per track")
  entry = entries[0]
  children = {box.type: box for box in sample_entry_children(data, entry)}
  if entry.type in {b"hvc1", b"hev1"}:
    hvcc = children.get(b"hvcC")
    if hvcc is None:
      raise InvalidRecordingError("HEVC sample entry is missing hvcC")
    config = bytes(data[hvcc.payload_start:hvcc.end])
    return Track(track_id, entry.type, hevc_codec(config, entry.type), (config[21] & 3) + 1, 2, timescale)
  if entry.type in {b"avc1", b"avc3"}:
    avcc = children.get(b"avcC")
    if avcc is None or avcc.size < avcc.header_size + 5:
      raise InvalidRecordingError("AVC sample entry is missing avcC")
    config = bytes(data[avcc.payload_start:avcc.end])
    codec = f"{entry.type.decode()}.{config[1]:02X}{config[2]:02X}{config[3]:02X}"
    return Track(track_id, entry.type, codec, (config[4] & 3) + 1, 1, timescale)
  if entry.type == b"mp4a":
    return Track(track_id, entry.type, "mp4a.40.2", None, None, timescale)
  return None


def protection_boxes(original_type: bytes, kid: bytes) -> bytes:
  frma = make_box(b"frma", original_type)
  schm = make_box(b"schm", b"\0\0\0\0cenc\0\x01\0\0")
  tenc = make_box(b"tenc", b"\0\0\0\0\0\0\x01\x10" + kid)
  return make_box(b"sinf", frma + schm + make_box(b"schi", tenc))


def transform_sample_entry(data: bytes | bytearray, entry: Box, kid: bytes) -> bytes:
  raw = bytes(data[entry.start:entry.end])
  if entry.type not in VIDEO_SAMPLE_TYPES | AUDIO_SAMPLE_TYPES:
    return raw
  encrypted_type = b"encv" if entry.type in VIDEO_SAMPLE_TYPES else b"enca"
  return make_box(encrypted_type, raw[8:] + protection_boxes(entry.type, kid))


def transform_moov_box(data: bytes | bytearray, box: Box, kid: bytes) -> bytes:
  if box.type == b"stsd":
    prefix = bytes(data[box.payload_start:box.payload_start + 8])
    return make_box(box.type, prefix + b"".join(transform_sample_entry(data, entry, kid) for entry in sample_entries(data, box)))
  if box.type not in CONTAINER_TYPES:
    return bytes(data[box.start:box.end])
  payload = b"".join(transform_moov_box(data, nested, kid) for nested in read_boxes(data, box.payload_start, box.end))
  if box.type == b"moov":
    pssh_payload = b"\x01\0\0\0" + COMMON_PSSH_SYSTEM_ID + struct.pack(">I", 1) + kid + b"\0\0\0\0"
    payload += make_box(b"pssh", pssh_payload)
  return make_box(box.type, payload)


def fullbox_flags(data: bytes | bytearray, box: Box) -> int:
  return int.from_bytes(data[box.payload_start + 1:box.payload_start + 4], "big")


def parse_tfhd(data: bytes | bytearray, box: Box, moof_start: int) -> tuple[int, int, int | None, int | None]:
  flags = fullbox_flags(data, box)
  cursor = box.payload_start + 4
  track_id = struct.unpack_from(">I", data, cursor)[0]
  cursor += 4
  if flags & 0x000001:
    base_data_offset = struct.unpack_from(">Q", data, cursor)[0]
    cursor += 8
  elif flags & 0x020000:
    base_data_offset = moof_start
  else:
    raise InvalidRecordingError("CENC packaging requires default-base-is-moof fragments")
  if flags & 0x000002:
    cursor += 4
  default_sample_duration = None
  if flags & 0x000008:
    default_sample_duration = struct.unpack_from(">I", data, cursor)[0]
    cursor += 4
  default_sample_size = None
  if flags & 0x000010:
    default_sample_size = struct.unpack_from(">I", data, cursor)[0]
    cursor += 4
  return track_id, base_data_offset, default_sample_duration, default_sample_size


def parse_trun(data: bytes | bytearray, box: Box, default_sample_duration: int | None, default_sample_size: int | None,
               previous_end: int | None, base_data_offset: int) -> Run:
  flags = fullbox_flags(data, box)
  cursor = box.payload_start + 4
  sample_count = struct.unpack_from(">I", data, cursor)[0]
  cursor += 4
  if flags & 0x000001:
    data_offset = base_data_offset + struct.unpack_from(">i", data, cursor)[0]
    cursor += 4
  elif previous_end is not None:
    data_offset = previous_end
  else:
    raise InvalidRecordingError("first trun must declare a data offset")
  if flags & 0x000004:
    cursor += 4
  sample_sizes: list[int] = []
  sample_durations: list[int] = []
  for _ in range(sample_count):
    if flags & 0x000100:
      sample_duration = struct.unpack_from(">I", data, cursor)[0]
      cursor += 4
    elif default_sample_duration is not None:
      sample_duration = default_sample_duration
    else:
      raise InvalidRecordingError("fragment does not declare sample durations")
    sample_durations.append(sample_duration)
    if flags & 0x000200:
      sample_size = struct.unpack_from(">I", data, cursor)[0]
      cursor += 4
    elif default_sample_size is not None:
      sample_size = default_sample_size
    else:
      raise InvalidRecordingError("fragment does not declare sample sizes")
    sample_sizes.append(sample_size)
    if flags & 0x000400:
      cursor += 4
    if flags & 0x000800:
      cursor += 4
  if cursor != box.end:
    raise InvalidRecordingError("invalid trun box")
  return Run(data_offset, tuple(sample_sizes), tuple(sample_durations))


def encrypt_sample(data: bytearray, mv: memoryview, offset: int, size: int, track: Track, aes: algorithms.AES, iv: bytes) -> bytes:
  if offset < 0 or offset + size > len(data):
    raise InvalidRecordingError("sample is outside the MP4 file")
  encryptor = Cipher(aes, modes.CTR(iv)).encryptor()
  if track.nal_length_size is None or track.nal_header_size is None:
    if size > 0:
      seg = mv[offset:offset + size]
      encryptor.update_into(seg, seg)
    encryptor.finalize()
    return iv

  cursor = offset
  end = offset + size
  subsamples: list[tuple[int, int]] = []
  while cursor < end:
    length_end = cursor + track.nal_length_size
    if length_end > end:
      raise InvalidRecordingError("truncated NAL length")
    nal_size = struct.unpack_from(">I", mv, cursor)[0] if track.nal_length_size == 4 else int.from_bytes(mv[cursor:length_end], "big")
    if nal_size < track.nal_header_size or length_end + nal_size > end:
      raise InvalidRecordingError("invalid NAL size")
    clear_size = track.nal_length_size + track.nal_header_size
    encrypted_size = nal_size - track.nal_header_size
    encrypted_start = cursor + clear_size
    if encrypted_size > 0:
      seg = mv[encrypted_start:encrypted_start + encrypted_size]
      encryptor.update_into(seg, seg)
    subsamples.append((clear_size, encrypted_size))
    cursor = length_end + nal_size
  encryptor.finalize()
  if len(subsamples) > 0xffff:
    raise InvalidRecordingError("too many CENC subsamples")
  entry = bytearray(18 + 6 * len(subsamples))
  entry[:16] = iv
  struct.pack_into(">H", entry, 16, len(subsamples))
  pos = 18
  for clear_size, encrypted_size in subsamples:
    struct.pack_into(">HI", entry, pos, clear_size, encrypted_size)
    pos += 6
  return bytes(entry)


def fragment_auxiliary_info(
  data: bytearray, moof: Box, tracks: dict[int, Track], aes: algorithms.AES, mv: memoryview | None = None,
  primary_track: Track | None = None,
) -> tuple[dict[int, AuxiliaryInfo], tuple[float, float] | None]:
  view = mv if mv is not None else memoryview(data)
  result: dict[int, AuxiliaryInfo] = {}
  primary_timing: tuple[float, float] | None = None
  for traf in (box for box in read_boxes(data, moof.payload_start, moof.end) if box.type == b"traf"):
    tfhd = child(data, traf, b"tfhd")
    track_id, base_data_offset, default_sample_duration, default_sample_size = parse_tfhd(data, tfhd, moof.start)
    track = tracks.get(track_id)
    if track is None:
      raise InvalidRecordingError(f"unsupported track {track_id}")
    runs: list[Run] = []
    previous_end = None
    total_samples = 0
    duration = 0
    for trun in (box for box in read_boxes(data, traf.payload_start, traf.end) if box.type == b"trun"):
      run = parse_trun(data, trun, default_sample_duration, default_sample_size, previous_end, base_data_offset)
      runs.append(run)
      total_samples += len(run.sample_sizes)
      if primary_track is not None and track_id == primary_track.track_id:
        duration += sum(run.sample_durations)
      previous_end = run.data_offset + sum(run.sample_sizes)
    if primary_track is not None and track_id == primary_track.track_id and primary_timing is None:
      tfdt = child(data, traf, b"tfdt")
      decode_time = struct.unpack_from(">Q" if data[tfdt.payload_start] == 1 else ">I", data, tfdt.payload_start + 4)[0]
      primary_timing = (decode_time / primary_track.timescale, duration / primary_track.timescale)

    ivs = os.urandom(16 * total_samples)
    iv_pos = 0
    entries: list[bytes] = []
    for run in runs:
      sample_offset = run.data_offset
      for sample_size in run.sample_sizes:
        iv = ivs[iv_pos:iv_pos + 16]
        iv_pos += 16
        entry = encrypt_sample(data, view, sample_offset, sample_size, track, aes, iv)
        if len(entry) > 255:
          raise InvalidRecordingError("CENC auxiliary sample information is too large")
        entries.append(entry)
        sample_offset += sample_size
    result[traf.start] = AuxiliaryInfo(tuple(entries), track.nal_length_size is not None)
  return result, primary_timing


def patch_trun_data_offset(data: bytes | bytearray, box: Box, delta: int) -> bytes:
  raw = bytearray(data[box.start:box.end])
  if fullbox_flags(data, box) & 0x000001:
    offset_position = box.header_size + 8
    previous = struct.unpack_from(">i", raw, offset_position)[0]
    struct.pack_into(">i", raw, offset_position, previous + delta)
  return bytes(raw)


def transform_moof(data: bytes | bytearray, moof: Box, auxiliary: dict[int, AuxiliaryInfo]) -> bytes:
  added_size = sum(info.added_size for info in auxiliary.values())
  payload = bytearray()
  for nested in read_boxes(data, moof.payload_start, moof.end):
    if nested.type != b"traf":
      payload += data[nested.start:nested.end]
      continue
    info = auxiliary[nested.start]
    traf_payload = bytearray()
    for traf_child in read_boxes(data, nested.payload_start, nested.end):
      if traf_child.type == b"trun":
        traf_payload += patch_trun_data_offset(data, traf_child, added_size)
      else:
        traf_payload += data[traf_child.start:traf_child.end]

    traf_start_in_moof = 8 + len(payload)
    saiz_len = 17 + len(info.entries)
    saio_len = 20
    senc_start_in_moof = traf_start_in_moof + 8 + len(traf_payload) + saiz_len + saio_len
    saiz, saio, senc = info.boxes(senc_start_in_moof + 16)
    payload += make_box(b"traf", bytes(traf_payload) + saiz + saio + senc)
  transformed = make_box(b"moof", bytes(payload))
  if len(transformed) != moof.size + added_size:
    raise InvalidRecordingError("unexpected CENC moof size")
  return transformed


def fragment_timing(data: bytes | bytearray, moof: Box, track: Track) -> tuple[float, float]:
  for traf in (box for box in read_boxes(data, moof.payload_start, moof.end) if box.type == b"traf"):
    tfhd = child(data, traf, b"tfhd")
    track_id, base_data_offset, default_sample_duration, default_sample_size = parse_tfhd(data, tfhd, moof.start)
    if track_id != track.track_id:
      continue
    tfdt = child(data, traf, b"tfdt")
    decode_time = struct.unpack_from(">Q" if data[tfdt.payload_start] == 1 else ">I", data, tfdt.payload_start + 4)[0]
    duration = 0
    previous_end = None
    for trun in (box for box in read_boxes(data, traf.payload_start, traf.end) if box.type == b"trun"):
      run = parse_trun(data, trun, default_sample_duration, default_sample_size, previous_end, base_data_offset)
      duration += sum(run.sample_durations)
      previous_end = run.data_offset + sum(run.sample_sizes)
    return decode_time / track.timescale, duration / track.timescale
  raise InvalidRecordingError("media fragment is missing the primary video track")


def derive_cenc_key(folder_key: bytes, owner: str, key_id: str, path: str) -> tuple[bytes, bytes]:
  if len(folder_key) != 32:
    raise ValueError("folder key must be 256 bits")
  key = HKDF(
    algorithm=hashes.SHA256(),
    length=32,
    salt=f"asius-data-cenc-v2:{owner}:{key_id}".encode(),
    info=path.encode(),
  ).derive(folder_key)
  kid = hashlib.sha256(f"asius-data-cenc-kid-v1:{owner}:{key_id}:{path}".encode()).digest()[:16]
  return key, kid


def recording_start_offset(data, moov):
  """Read the first saved frame's position within its encoder segment."""
  udta = next((b for b in read_boxes(data, moov.payload_start, moov.end) if b.type == b'udta'), None)
  if udta is None:
    return 0
  meta = next((b for b in read_boxes(data, udta.payload_start, udta.end) if b.type == b'meta'), None)
  if meta is None:
    return 0
  children = read_boxes(data, meta.payload_start + 4, meta.end)
  keys = next((b for b in children if b.type == b'keys'), None)
  values = next((b for b in children if b.type == b'ilst'), None)
  if keys is None or values is None:
    return 0
  names = read_boxes(data, keys.payload_start + 8, keys.end)
  for item in read_boxes(data, values.payload_start, values.end):
    index = int.from_bytes(item.type, 'big') - 1
    if not 0 <= index < len(names):
      continue
    name = names[index]
    if data[name.payload_start:name.end] != b'ai.asius.startOffsetMs':
      continue
    value = child(data, item, b'data')
    offset = int(data[value.payload_start + 8:value.end])
    if not 0 <= offset <= 90000:
      raise InvalidRecordingError('invalid recording start offset')
    return offset
  return 0


def _build_mp4_parts_unchecked(
  clear: bytearray, clear_mv: memoryview, cenc: tuple[bytes, bytes] | None
) -> tuple[list[list[bytes | memoryview]], int, dict[str, Any], str]:
  top_level = recording_boxes(clear)
  moov = next((box for box in top_level if box.type == b"moov"), None)
  first_moof = next((box for box in top_level if box.type == b"moof"), None)
  if moov is None or first_moof is None or moov.start > first_moof.start:
    raise InvalidRecordingError("input must be a fast-start fragmented MP4")

  tracks = {
    track.track_id: track
    for trak in (box for box in read_boxes(clear, moov.payload_start, moov.end) if box.type == b"trak")
    if (track := parse_track(clear, trak)) is not None
  }
  primary = next((track for track in tracks.values() if track.sample_type in VIDEO_SAMPLE_TYPES), None)
  if primary is None:
    raise InvalidRecordingError("MP4 has no supported video track")

  aes = algorithms.AES(cenc[0]) if cenc is not None else None
  timings: list[tuple[float, float]] = []
  dropped_mfra = any(box.type == b"mfra" for box in top_level)
  same_as_source = cenc is None and not dropped_mfra and top_level[-1].end == len(clear)
  source_hash = hashlib.sha256()
  whole_hash = None if same_as_source else hashlib.sha256()
  fragment_parts: list[list[bytes | memoryview]] = []
  fragments: list[dict[str, Any]] = []
  offset = 0

  current_kind = "init"
  current_parts: list[bytes | memoryview] = []
  current_hash = hashlib.sha256()
  current_length = 0

  def add_part(part: bytes | memoryview) -> None:
    nonlocal current_length
    current_parts.append(part)
    current_hash.update(part)
    if whole_hash is not None:
      whole_hash.update(part)
    current_length += len(part)

  def finish_fragment() -> None:
    nonlocal offset, current_parts, current_hash, current_length
    if not current_parts:
      return
    fragment_parts.append(current_parts)
    fragments.append({
      "kind": current_kind,
      "offset": offset,
      "length": current_length,
      "sha256": b64url(current_hash.digest()),
    })
    offset += current_length
    current_parts = []
    current_hash = hashlib.sha256()
    current_length = 0

  # Hash source bytes before in-place encryption, then hash the output fragment
  # while its moof and mdat pages are still resident in cache.
  index = 0
  while index < len(top_level):
    box = top_level[index]
    source_hash.update(clear_mv[box.start:box.end])
    if box.type == b"moof":
      if index + 1 >= len(top_level) or top_level[index + 1].type != b"mdat":
        raise InvalidRecordingError("media fragment is missing its mdat")
      mdat = top_level[index + 1]
      source_hash.update(clear_mv[mdat.start:mdat.end])
      if aes is not None:
        auxiliary, timing = fragment_auxiliary_info(clear, box, tracks, aes, clear_mv, primary)
        if timing is None:
          raise InvalidRecordingError("media fragment is missing the primary video track")
        moof_data = transform_moof(clear, box, auxiliary)
      else:
        timing = fragment_timing(clear, box, primary)
        moof_data = clear_mv[box.start:box.end]
      timings.append(timing)
      if current_kind == "init":
        finish_fragment()
        current_kind = "media"
      else:
        finish_fragment()
      add_part(moof_data)
      add_part(clear_mv[mdat.start:mdat.end])
      index += 2
      continue

    if box.type != b"mfra":
      if box.type == b"moov" and cenc is not None:
        add_part(transform_moov_box(clear, box, cenc[1]))
      else:
        add_part(clear_mv[box.start:box.end])
    index += 1

  if top_level[-1].end < len(clear):
    source_hash.update(clear_mv[top_level[-1].end:])
  finish_fragment()
  if len(fragment_parts) < 2:
    raise InvalidRecordingError("packaged MP4 has no media fragments")
  source_checksum = b64url(source_hash.digest())

  for fragment, (start_time, duration) in zip(fragments[1:], timings, strict=True):
    fragment["timeMs"] = round(start_time * 1000)
    fragment["durationMs"] = max(1, round(duration * 1000))
  media = {
    "v": PROTOCOL_VERSION,
    **({"alg": "CENC-A256CTR", "kid": b64url(cenc[1])} if cenc is not None else {"alg": "none"}),
    "codec": primary.codec,
    "startOffsetMs": recording_start_offset(clear, moov),
    "contentType": f'video/mp4; codecs="{primary.codec}"',
    "plaintextLength": len(clear),
    **({"discardedBytes": len(clear) - top_level[-1].end} if top_level[-1].end < len(clear) else {}),
    "storedLength": offset,
    "checksumSha256": source_checksum if whole_hash is None else b64url(whole_hash.digest()),
    "fragments": fragments,
  }
  return fragment_parts, offset, media, source_checksum


def _build_mp4_parts(
  clear: bytearray, clear_mv: memoryview, cenc: tuple[bytes, bytes] | None
) -> tuple[list[list[bytes | memoryview]], int, dict[str, Any], str]:
  try:
    return _build_mp4_parts_unchecked(clear, clear_mv, cenc)
  except InvalidRecordingError:
    raise
  except (struct.error, IndexError, ValueError) as error:
    raise InvalidRecordingError("invalid MP4 metadata") from error


# A bounded MP4 UUID box stores the signed seek index before the media payload.
# It is excluded from fragment hashes to avoid a self-referential signature.
INDEX_BYTES = 65536
INDEX_UUID = b"ASIUS-INDEX-V001"


def _make_index_box(payload_length: int, media: dict[str, Any], owner: str, path: str, key_id: str | None, keys) -> tuple[bytes, dict[str, Any]]:
  import json
  if (media["alg"] == "none") != (key_id is None):
    raise ValueError("MP4 index key ID does not match its encryption")
  indexed = media | {"owner": owner, "path": path, **({"keyId": key_id} if key_id is not None else {}),
                     "signingKey": keys.signing_key,
                     "storedLength": payload_length + INDEX_BYTES,
                     "fragments": [fragment | {"offset": fragment["offset"] + INDEX_BYTES} for fragment in media["fragments"]]}
  indexed["signature"] = keys.sign_storage("storage-index", indexed)
  encoded = json.dumps(indexed, separators=(",", ":")).encode()
  if len(encoded) > INDEX_BYTES - 28:
    raise ValueError("MP4 index exceeds reserved space")
  box = struct.pack(">I4s", INDEX_BYTES, b"uuid") + INDEX_UUID + struct.pack(">I", len(encoded)) + encoded
  return box.ljust(INDEX_BYTES, b"\0"), indexed


class _PartsReader:
  """Read-only BinaryIO view over packaged MP4 memory slices without bouncing through a temp file."""
  def __init__(self, parts: list[bytes | memoryview], total: int):
    self._parts = parts
    self._total = total
    self._idx = 0
    self._off = 0
    self._pos = 0

  def readable(self) -> bool:
    return True

  def seekable(self) -> bool:
    return True

  def tell(self) -> int:
    return self._pos

  def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
    if whence == os.SEEK_SET:
      target = offset
    elif whence == os.SEEK_CUR:
      target = self._pos + offset
    elif whence == os.SEEK_END:
      target = self._total + offset
    else:
      raise ValueError("invalid whence")
    if target < 0:
      raise ValueError("negative seek position")
    target = min(target, self._total)
    self._pos = target
    rem = target
    for idx, part in enumerate(self._parts):
      plen = len(part)
      if rem < plen:
        self._idx = idx
        self._off = rem
        return self._pos
      rem -= plen
    self._idx = len(self._parts)
    self._off = 0
    return self._pos

  def read(self, size: int = -1) -> bytes:
    if self._pos >= self._total or size == 0:
      return b""
    remaining = (self._total - self._pos) if (size is None or size < 0) else min(size, self._total - self._pos)
    chunks: list[bytes | memoryview] = []
    while remaining > 0 and self._idx < len(self._parts):
      part = self._parts[self._idx]
      avail = len(part) - self._off
      take = avail if avail <= remaining else remaining
      chunk = part[self._off:self._off + take]
      self._off += take
      self._pos += take
      remaining -= take
      if self._off == len(part):
        self._idx += 1
        self._off = 0
      if not chunks and remaining == 0:
        return bytes(chunk)
      chunks.append(chunk)
    return b"".join(chunks)


@contextmanager
def open_packaged_mp4(source: str | Path, cenc: tuple[bytes, bytes] | None,
                      owner: str, path: str, key_id: str | None, keys):
  """Package, sign, and hash an indexed MP4 in memory and yield a streaming reader (zero temp-file I/O)."""
  source_path = Path(source)
  with source_path.open("rb") as f:
    size = os.fstat(f.fileno()).st_size
    clear = bytearray(size)
    if size:
      read = f.readinto(clear)
      if read != size:
        del clear[read:]
  clear_mv = memoryview(clear)
  fragment_parts: list[list[bytes | memoryview]] = []
  try:
    fragment_parts, stored_length, media, source_checksum = _build_mp4_parts(clear, clear_mv, cenc)
    header, indexed = _make_index_box(stored_length, media, owner, path, key_id, keys)
    flat_parts: list[bytes | memoryview] = [header]
    digest = hashlib.sha256()
    digest.update(header)
    for parts in fragment_parts:
      for part in parts:
        digest.update(part)
        flat_parts.append(part)
    total_size = len(header) + stored_length
    reader = cast(BinaryIO, _PartsReader(flat_parts, total_size))
    yield reader, indexed, b64url(digest.digest()), source_checksum, total_size
  finally:
    for parts in fragment_parts:
      for part in parts:
        if isinstance(part, memoryview):
          part.release()
    clear_mv.release()


def package_indexed_mp4(source: str | Path, destination: str | Path, cenc: tuple[bytes, bytes] | None,
                        owner: str, path: str, key_id: str | None, keys) -> tuple[dict[str, Any], str, str, int]:
  """Package, sign, hash, and write an indexed MP4 in one pass without duplicating the payload in memory."""
  destination = Path(destination)
  temporary_path = None
  with open_packaged_mp4(source, cenc, owner, path, key_id, keys) as (reader, indexed, checksum, source_checksum, total_size):
    try:
      with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent, prefix=f".{destination.name}.",
                                       suffix=".tmp", delete=False) as dest:
        temporary_path = Path(dest.name)
        while chunk := reader.read(1 << 20):
          dest.write(chunk)
        dest.flush()
        os.fsync(dest.fileno())
      os.replace(temporary_path, destination)
      temporary_path = None
      return indexed, checksum, source_checksum, total_size
    finally:
      if temporary_path is not None:
        try:
          temporary_path.unlink()
        except FileNotFoundError:
          pass
