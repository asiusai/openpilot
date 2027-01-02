#include "system/loggerd/storage_uploader/mp4_cenc.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

#include "system/loggerd/storage_uploader/crypto.h"

namespace storage {

namespace {

constexpr uint8_t kCommonPsshSystemId[16] = {
  0x10, 0x77, 0xef, 0xec, 0xc0, 0xb2, 0x4d, 0x02,
  0xac, 0xe3, 0x3c, 0x1e, 0x52, 0xe2, 0xfb, 0x4b,
};

struct Box {
  size_t start = 0;
  size_t size = 0;
  char type[4] = {0, 0, 0, 0};
  size_t header_size = 8;

  size_t payload_start() const { return start + header_size; }
  size_t end() const { return start + size; }
  bool is(const char t[4]) const { return std::memcmp(type, t, 4) == 0; }
  std::string type_str() const { return std::string(type, 4); }
};

struct Track {
  uint32_t track_id = 0;
  char sample_type[4] = {0, 0, 0, 0};
  std::string codec;
  bool has_nal = false;
  uint32_t nal_length_size = 0;
  uint32_t nal_header_size = 0;
  uint32_t timescale = 0;
};

struct Run {
  int64_t data_offset = 0;
  std::vector<uint32_t> sample_sizes;
  std::vector<uint32_t> sample_durations;
};

struct AuxiliaryInfo {
  std::vector<std::vector<uint8_t>> entries;
  bool subsamples = false;

  size_t added_size() const {
    size_t entries_bytes = 0;
    for (const auto &e : entries) entries_bytes += e.size();
    return 17 + entries.size() + 20 + 16 + entries_bytes;
  }
};

bool is_container_type(const Box &b) {
  return b.is("moov") || b.is("trak") || b.is("mdia") || b.is("minf") || b.is("stbl");
}

bool is_video_sample_type(const char t[4]) {
  return std::memcmp(t, "avc1", 4) == 0 || std::memcmp(t, "avc3", 4) == 0 ||
         std::memcmp(t, "hvc1", 4) == 0 || std::memcmp(t, "hev1", 4) == 0;
}

bool is_audio_sample_type(const char t[4]) {
  return std::memcmp(t, "mp4a", 4) == 0;
}

uint32_t read_be32(const uint8_t *data, size_t off, size_t end) {
  if (off + 4 > end) throw InvalidRecordingError("truncated MP4 metadata");
  return (static_cast<uint32_t>(data[off]) << 24) |
         (static_cast<uint32_t>(data[off + 1]) << 16) |
         (static_cast<uint32_t>(data[off + 2]) << 8) |
         static_cast<uint32_t>(data[off + 3]);
}

int32_t read_be32s(const uint8_t *data, size_t off, size_t end) {
  return static_cast<int32_t>(read_be32(data, off, end));
}

uint64_t read_be64(const uint8_t *data, size_t off, size_t end) {
  if (off + 8 > end) throw InvalidRecordingError("truncated MP4 metadata");
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v = (v << 8) | data[off + static_cast<size_t>(i)];
  return v;
}

void append_be16(std::vector<uint8_t> &out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void append_be32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void append_bytes(std::vector<uint8_t> &out, const void *src, size_t n) {
  if (n == 0) return;
  const uint8_t *p = reinterpret_cast<const uint8_t *>(src);
  out.insert(out.end(), p, p + n);
}

std::vector<uint8_t> make_box(const char type[4], const uint8_t *payload, size_t payload_len) {
  uint64_t sz = static_cast<uint64_t>(payload_len) + 8;
  if (sz >= (1ULL << 32)) {
    throw std::runtime_error("unsupported MP4 box");
  }
  std::vector<uint8_t> out;
  out.reserve(static_cast<size_t>(sz));
  append_be32(out, static_cast<uint32_t>(sz));
  append_bytes(out, type, 4);
  append_bytes(out, payload, payload_len);
  return out;
}

std::vector<uint8_t> make_box(const char type[4], const std::vector<uint8_t> &payload) {
  return make_box(type, payload.data(), payload.size());
}

std::vector<Box> read_boxes(const uint8_t *data, size_t total_len, size_t start, size_t end, bool allow_truncated = false) {
  if (start > end || end > total_len) {
    throw InvalidRecordingError("invalid MP4 box bounds");
  }
  std::vector<Box> boxes;
  size_t cursor = start;
  while (cursor < end) {
    if (end - cursor < 8) {
      if (allow_truncated) break;
      throw InvalidRecordingError("truncated MP4 box header");
    }
    uint64_t sz = read_be32(data, cursor, end);
    size_t hdr_size = 8;
    if (sz == 1) {
      if (end - cursor < 16) {
        if (allow_truncated) break;
        throw InvalidRecordingError("truncated extended MP4 box header");
      }
      sz = read_be64(data, cursor + 8, end);
      hdr_size = 16;
    } else if (sz == 0) {
      sz = end - cursor;
    }
    if (allow_truncated && sz >= hdr_size && sz > end - cursor) {
      break;
    }
    if (sz < hdr_size || sz > end - cursor) {
      throw InvalidRecordingError("invalid MP4 box size");
    }
    Box b;
    b.start = cursor;
    b.size = static_cast<size_t>(sz);
    std::memcpy(b.type, data + cursor + 4, 4);
    b.header_size = hdr_size;
    boxes.push_back(b);
    cursor += b.size;
  }
  if (cursor != end && !allow_truncated) {
    throw InvalidRecordingError("unaligned MP4 boxes");
  }
  return boxes;
}

std::vector<Box> recording_boxes(const uint8_t *data, size_t total_len) {
  auto boxes = read_boxes(data, total_len, 0, total_len, true);
  for (size_t i = 0; i < boxes.size(); ++i) {
    if (boxes[i].is("moof") && (i + 1 == boxes.size() || !boxes[i + 1].is("mdat"))) {
      boxes.resize(i);
      return boxes;
    }
  }
  return boxes;
}

Box find_child(const uint8_t *data, size_t total_len, const Box &parent, const char type[4]) {
  for (const auto &b : read_boxes(data, total_len, parent.payload_start(), parent.end())) {
    if (b.is(type)) return b;
  }
  throw InvalidRecordingError("MP4 is missing " + std::string(type, 4) + " metadata");
}

bool find_optional_child(const uint8_t *data, size_t total_len, const Box &parent, const char type[4], Box &out) {
  for (const auto &b : read_boxes(data, total_len, parent.payload_start(), parent.end())) {
    if (b.is(type)) {
      out = b;
      return true;
    }
  }
  return false;
}

std::vector<Box> sample_entries(const uint8_t *data, size_t total_len, const Box &stsd) {
  if (stsd.size < stsd.header_size + 8) {
    throw InvalidRecordingError("invalid stsd box");
  }
  auto entries = read_boxes(data, total_len, stsd.payload_start() + 8, stsd.end());
  uint32_t count = read_be32(data, stsd.payload_start() + 4, stsd.end());
  if (entries.size() != count) {
    throw InvalidRecordingError("invalid stsd entry count");
  }
  return entries;
}

std::vector<Box> sample_entry_children(const uint8_t *data, size_t total_len, const Box &entry) {
  size_t children_start = 0;
  if (is_video_sample_type(entry.type)) {
    children_start = entry.start + 86;
  } else if (is_audio_sample_type(entry.type)) {
    children_start = entry.start + 36;
  } else {
    return {};
  }
  if (children_start > entry.end()) {
    throw InvalidRecordingError("invalid sample entry");
  }
  return read_boxes(data, total_len, children_start, entry.end());
}

uint32_t reverse_bits32(uint32_t v) {
  uint32_t r = 0;
  for (int i = 0; i < 32; ++i) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

std::string hevc_codec(const uint8_t *cfg, size_t cfg_len, const char sample_type[4]) {
  if (cfg_len < 23 || cfg[0] != 1) {
    throw InvalidRecordingError("invalid hvcC configuration");
  }
  uint8_t profile_space = (cfg[1] >> 6) & 3;
  std::string profile_prefix;
  if (profile_space >= 1 && profile_space <= 3) {
    profile_prefix.push_back("ABC"[profile_space - 1]);
  }
  uint32_t profile_idc = cfg[1] & 0x1f;
  uint32_t compat = reverse_bits32(read_be32(cfg, 2, cfg_len));
  char tier = (cfg[1] & 0x20) ? 'H' : 'L';
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string constraints;
  constraints.reserve(12);
  for (int i = 6; i < 12; ++i) {
    constraints.push_back(kHex[cfg[i] >> 4]);
    constraints.push_back(kHex[cfg[i] & 0xF]);
  }
  while (!constraints.empty() && constraints.back() == '0') constraints.pop_back();
  if (constraints.size() % 2 == 1) constraints.push_back('0');

  char buf[128];
  std::snprintf(buf, sizeof(buf), "%.4s.%s%u.%X.%c%u%s%s",
                sample_type, profile_prefix.c_str(), profile_idc, compat, tier,
                static_cast<unsigned>(cfg[12]),
                constraints.empty() ? "" : ".", constraints.c_str());
  return buf;
}

bool parse_track(const uint8_t *data, size_t total_len, const Box &trak, Track &out) {
  Box tkhd = find_child(data, total_len, trak, "tkhd");
  if (tkhd.payload_start() >= tkhd.end()) throw InvalidRecordingError("invalid tkhd box");
  uint8_t tkhd_ver = data[tkhd.payload_start()];
  size_t track_id_off = tkhd.payload_start() + (tkhd_ver == 1 ? 20 : 12);
  uint32_t track_id = read_be32(data, track_id_off, tkhd.end());

  Box mdia = find_child(data, total_len, trak, "mdia");
  Box mdhd = find_child(data, total_len, mdia, "mdhd");
  if (mdhd.payload_start() >= mdhd.end()) throw InvalidRecordingError("invalid mdhd box");
  uint8_t mdhd_ver = data[mdhd.payload_start()];
  size_t ts_off = mdhd.payload_start() + (mdhd_ver == 1 ? 20 : 12);
  uint32_t timescale = read_be32(data, ts_off, mdhd.end());
  if (timescale == 0) throw InvalidRecordingError("invalid media timescale");

  Box minf = find_child(data, total_len, mdia, "minf");
  Box stbl = find_child(data, total_len, minf, "stbl");
  Box stsd = find_child(data, total_len, stbl, "stsd");
  auto entries = sample_entries(data, total_len, stsd);
  if (entries.size() != 1) {
    throw InvalidRecordingError("CENC packaging requires one sample description per track");
  }
  const Box &entry = entries[0];
  auto children = sample_entry_children(data, total_len, entry);

  out = Track{};
  out.track_id = track_id;
  std::memcpy(out.sample_type, entry.type, 4);
  out.timescale = timescale;

  if (entry.is("hvc1") || entry.is("hev1")) {
    const Box *hvcc = nullptr;
    for (const auto &c : children) {
      if (c.is("hvcC")) {
        hvcc = &c;
        break;
      }
    }
    if (!hvcc) throw InvalidRecordingError("HEVC sample entry is missing hvcC");
    const uint8_t *cfg = data + hvcc->payload_start();
    size_t cfg_len = hvcc->end() - hvcc->payload_start();
    out.codec = hevc_codec(cfg, cfg_len, entry.type);
    out.has_nal = true;
    out.nal_length_size = (cfg[21] & 3u) + 1u;
    out.nal_header_size = 2;
    return true;
  }
  if (entry.is("avc1") || entry.is("avc3")) {
    const Box *avcc = nullptr;
    for (const auto &c : children) {
      if (c.is("avcC")) {
        avcc = &c;
        break;
      }
    }
    if (!avcc || avcc->size < avcc->header_size + 5) {
      throw InvalidRecordingError("AVC sample entry is missing avcC");
    }
    const uint8_t *cfg = data + avcc->payload_start();
    char cbuf[32];
    std::snprintf(cbuf, sizeof(cbuf), "%.4s.%02X%02X%02X", entry.type, cfg[1], cfg[2], cfg[3]);
    out.codec = cbuf;
    out.has_nal = true;
    out.nal_length_size = (cfg[4] & 3u) + 1u;
    out.nal_header_size = 1;
    return true;
  }
  if (entry.is("mp4a")) {
    out.codec = "mp4a.40.2";
    out.has_nal = false;
    return true;
  }
  return false;
}

std::vector<uint8_t> protection_boxes(const char orig_type[4], const uint8_t kid[16]) {
  auto frma = make_box("frma", reinterpret_cast<const uint8_t *>(orig_type), 4);
  const uint8_t schm_payload[12] = {0, 0, 0, 0, 'c', 'e', 'n', 'c', 0, 1, 0, 0};
  auto schm = make_box("schm", schm_payload, sizeof(schm_payload));
  uint8_t tenc_payload[24] = {0, 0, 0, 0, 0, 0, 1, 16};
  std::memcpy(tenc_payload + 8, kid, 16);
  auto tenc = make_box("tenc", tenc_payload, sizeof(tenc_payload));
  auto schi = make_box("schi", tenc);

  std::vector<uint8_t> sinf_payload;
  sinf_payload.reserve(frma.size() + schm.size() + schi.size());
  append_bytes(sinf_payload, frma.data(), frma.size());
  append_bytes(sinf_payload, schm.data(), schm.size());
  append_bytes(sinf_payload, schi.data(), schi.size());
  return make_box("sinf", sinf_payload);
}

std::vector<uint8_t> transform_sample_entry(const uint8_t *data, const Box &entry, const uint8_t kid[16]) {
  if (!is_video_sample_type(entry.type) && !is_audio_sample_type(entry.type)) {
    return std::vector<uint8_t>(data + entry.start, data + entry.end());
  }
  const char *enc_type = is_video_sample_type(entry.type) ? "encv" : "enca";
  auto prot = protection_boxes(entry.type, kid);
  std::vector<uint8_t> payload;
  size_t raw_body_len = entry.end() - (entry.start + 8);
  payload.reserve(raw_body_len + prot.size());
  append_bytes(payload, data + entry.start + 8, raw_body_len);
  append_bytes(payload, prot.data(), prot.size());
  return make_box(enc_type, payload);
}

std::vector<uint8_t> transform_moov_box(const uint8_t *data, size_t total_len, const Box &box, const uint8_t kid[16]) {
  if (box.is("stsd")) {
    std::vector<uint8_t> payload(data + box.payload_start(), data + box.payload_start() + 8);
    for (const auto &entry : sample_entries(data, total_len, box)) {
      auto t = transform_sample_entry(data, entry, kid);
      append_bytes(payload, t.data(), t.size());
    }
    return make_box(box.type, payload);
  }
  if (!is_container_type(box)) {
    return std::vector<uint8_t>(data + box.start, data + box.end());
  }
  std::vector<uint8_t> payload;
  for (const auto &nested : read_boxes(data, total_len, box.payload_start(), box.end())) {
    auto t = transform_moov_box(data, total_len, nested, kid);
    append_bytes(payload, t.data(), t.size());
  }
  if (box.is("moov")) {
    std::vector<uint8_t> pssh_payload;
    pssh_payload.reserve(4 + 16 + 4 + 16 + 4);
    const uint8_t v1[4] = {1, 0, 0, 0};
    append_bytes(pssh_payload, v1, 4);
    append_bytes(pssh_payload, kCommonPsshSystemId, 16);
    append_be32(pssh_payload, 1);
    append_bytes(pssh_payload, kid, 16);
    append_be32(pssh_payload, 0);
    auto pssh = make_box("pssh", pssh_payload);
    append_bytes(payload, pssh.data(), pssh.size());
  }
  return make_box(box.type, payload);
}

uint32_t fullbox_flags(const uint8_t *data, const Box &box) {
  if (box.payload_start() + 4 > box.end()) throw InvalidRecordingError("truncated fullbox header");
  return (static_cast<uint32_t>(data[box.payload_start() + 1]) << 16) |
         (static_cast<uint32_t>(data[box.payload_start() + 2]) << 8) |
         static_cast<uint32_t>(data[box.payload_start() + 3]);
}

struct TfhdInfo {
  uint32_t track_id = 0;
  int64_t base_data_offset = 0;
  bool has_default_duration = false;
  uint32_t default_sample_duration = 0;
  bool has_default_size = false;
  uint32_t default_sample_size = 0;
};

TfhdInfo parse_tfhd(const uint8_t *data, const Box &box, size_t moof_start) {
  TfhdInfo info;
  uint32_t flags = fullbox_flags(data, box);
  size_t cursor = box.payload_start() + 4;
  info.track_id = read_be32(data, cursor, box.end());
  cursor += 4;
  if (flags & 0x000001u) {
    info.base_data_offset = static_cast<int64_t>(read_be64(data, cursor, box.end()));
    cursor += 8;
  } else if (flags & 0x020000u) {
    info.base_data_offset = static_cast<int64_t>(moof_start);
  } else {
    throw InvalidRecordingError("CENC packaging requires default-base-is-moof fragments");
  }
  if (flags & 0x000002u) {
    if (cursor + 4 > box.end()) throw InvalidRecordingError("truncated tfhd box");
    cursor += 4;
  }
  if (flags & 0x000008u) {
    info.has_default_duration = true;
    info.default_sample_duration = read_be32(data, cursor, box.end());
    cursor += 4;
  }
  if (flags & 0x000010u) {
    info.has_default_size = true;
    info.default_sample_size = read_be32(data, cursor, box.end());
    cursor += 4;
  }
  return info;
}

Run parse_trun(const uint8_t *data, const Box &box, const TfhdInfo &tfhd, bool has_prev_end, int64_t prev_end) {
  Run run;
  uint32_t flags = fullbox_flags(data, box);
  size_t cursor = box.payload_start() + 4;
  uint32_t sample_count = read_be32(data, cursor, box.end());
  cursor += 4;
  if (flags & 0x000001u) {
    int32_t rel = read_be32s(data, cursor, box.end());
    run.data_offset = tfhd.base_data_offset + static_cast<int64_t>(rel);
    cursor += 4;
  } else if (has_prev_end) {
    run.data_offset = prev_end;
  } else {
    throw InvalidRecordingError("first trun must declare a data offset");
  }
  if (flags & 0x000004u) {
    if (cursor + 4 > box.end()) throw InvalidRecordingError("truncated trun box");
    cursor += 4;
  }
  run.sample_sizes.reserve(sample_count);
  run.sample_durations.reserve(sample_count);
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint32_t sample_duration = 0;
    if (flags & 0x000100u) {
      sample_duration = read_be32(data, cursor, box.end());
      cursor += 4;
    } else if (tfhd.has_default_duration) {
      sample_duration = tfhd.default_sample_duration;
    } else {
      throw InvalidRecordingError("fragment does not declare sample durations");
    }
    run.sample_durations.push_back(sample_duration);

    uint32_t sz = 0;
    if (flags & 0x000200u) {
      sz = read_be32(data, cursor, box.end());
      cursor += 4;
    } else if (tfhd.has_default_size) {
      sz = tfhd.default_sample_size;
    } else {
      throw InvalidRecordingError("fragment does not declare sample sizes");
    }
    run.sample_sizes.push_back(sz);

    if (flags & 0x000400u) {
      if (cursor + 4 > box.end()) throw InvalidRecordingError("truncated trun sample flags");
      cursor += 4;
    }
    if (flags & 0x000800u) {
      if (cursor + 4 > box.end()) throw InvalidRecordingError("truncated trun composition offset");
      cursor += 4;
    }
  }
  if (cursor != box.end()) {
    throw InvalidRecordingError("invalid trun box");
  }
  return run;
}

std::vector<uint8_t> encrypt_sample(uint8_t *data, size_t total_len, int64_t offset, uint32_t size,
                                    const Track &track, const uint8_t key[32], const uint8_t iv[16],
                                    Aes256CtrCipher &cipher) {
  if (offset < 0 || static_cast<uint64_t>(offset) + size > total_len) {
    throw InvalidRecordingError("sample is outside the MP4 file");
  }
  cipher.reset(key, iv);
  if (!track.has_nal) {
    if (size > 0) {
      cipher.update_inplace(data + static_cast<size_t>(offset), size);
    }
    cipher.finalize();
    return std::vector<uint8_t>(iv, iv + 16);
  }

  size_t cursor = static_cast<size_t>(offset);
  size_t end = cursor + size;
  std::vector<std::pair<uint16_t, uint32_t>> subsamples;
  while (cursor < end) {
    size_t length_end = cursor + track.nal_length_size;
    if (length_end > end) throw InvalidRecordingError("truncated NAL length");
    uint32_t nal_size = 0;
    for (uint32_t b = 0; b < track.nal_length_size; ++b) {
      nal_size = (nal_size << 8) | data[cursor + b];
    }
    if (nal_size < track.nal_header_size || length_end + nal_size > end) {
      throw InvalidRecordingError("invalid NAL size");
    }
    uint32_t clear_size = track.nal_length_size + track.nal_header_size;
    uint32_t enc_size = nal_size - track.nal_header_size;
    size_t enc_start = cursor + clear_size;
    if (enc_size > 0) {
      cipher.update_inplace(data + enc_start, enc_size);
    }
    if (clear_size > 0xFFFFu) {
      throw InvalidRecordingError("CENC clear subsample length too large");
    }
    subsamples.emplace_back(static_cast<uint16_t>(clear_size), enc_size);
    cursor = length_end + nal_size;
  }
  cipher.finalize();
  if (subsamples.size() > 0xFFFFu) {
    throw InvalidRecordingError("too many CENC subsamples");
  }
  std::vector<uint8_t> entry;
  entry.reserve(18 + 6 * subsamples.size());
  append_bytes(entry, iv, 16);
  append_be16(entry, static_cast<uint16_t>(subsamples.size()));
  for (const auto &ss : subsamples) {
    append_be16(entry, ss.first);
    append_be32(entry, ss.second);
  }
  return entry;
}

uint64_t read_tfdt_decode_time(const uint8_t *data, const Box &tfdt) {
  if (tfdt.payload_start() >= tfdt.end()) throw InvalidRecordingError("invalid tfdt box");
  if (data[tfdt.payload_start()] == 1) {
    return read_be64(data, tfdt.payload_start() + 4, tfdt.end());
  }
  return read_be32(data, tfdt.payload_start() + 4, tfdt.end());
}

std::map<size_t, AuxiliaryInfo> fragment_auxiliary_info(
    uint8_t *data, size_t total_len, const Box &moof,
    const std::map<uint32_t, Track> &tracks,
    const uint8_t key[32], Aes256CtrCipher &cipher,
    const Track &primary_track,
    bool &has_timing, std::pair<double, double> &primary_timing) {
  std::map<size_t, AuxiliaryInfo> result;
  has_timing = false;
  for (const auto &traf : read_boxes(data, total_len, moof.payload_start(), moof.end())) {
    if (!traf.is("traf")) continue;
    Box tfhd_box = find_child(data, total_len, traf, "tfhd");
    TfhdInfo tfhd = parse_tfhd(data, tfhd_box, moof.start);
    auto tr_it = tracks.find(tfhd.track_id);
    if (tr_it == tracks.end()) {
      throw InvalidRecordingError("unsupported track " + std::to_string(tfhd.track_id));
    }
    const Track &track = tr_it->second;
    std::vector<Run> runs;
    bool has_prev_end = false;
    int64_t prev_end = 0;
    size_t total_samples = 0;
    uint64_t duration = 0;
    for (const auto &trun : read_boxes(data, total_len, traf.payload_start(), traf.end())) {
      if (!trun.is("trun")) continue;
      Run run = parse_trun(data, trun, tfhd, has_prev_end, prev_end);
      total_samples += run.sample_sizes.size();
      uint64_t run_bytes = 0;
      for (uint32_t sz : run.sample_sizes) run_bytes += sz;
      if (tfhd.track_id == primary_track.track_id) {
        for (uint32_t d : run.sample_durations) duration += d;
      }
      prev_end = run.data_offset + static_cast<int64_t>(run_bytes);
      has_prev_end = true;
      runs.push_back(std::move(run));
    }
    if (tfhd.track_id == primary_track.track_id && !has_timing) {
      Box tfdt = find_child(data, total_len, traf, "tfdt");
      uint64_t decode_time = read_tfdt_decode_time(data, tfdt);
      primary_timing = {
        static_cast<double>(decode_time) / static_cast<double>(primary_track.timescale),
        static_cast<double>(duration) / static_cast<double>(primary_track.timescale),
      };
      has_timing = true;
    }

    std::vector<uint8_t> ivs(16 * total_samples);
    if (!ivs.empty()) random_bytes(ivs.data(), ivs.size());
    size_t iv_pos = 0;
    AuxiliaryInfo aux;
    aux.subsamples = track.has_nal;
    aux.entries.reserve(total_samples);
    for (const auto &run : runs) {
      int64_t sample_offset = run.data_offset;
      for (uint32_t sample_size : run.sample_sizes) {
        auto entry = encrypt_sample(data, total_len, sample_offset, sample_size, track, key, ivs.data() + iv_pos, cipher);
        iv_pos += 16;
        if (entry.size() > 255) {
          throw InvalidRecordingError("CENC auxiliary sample information is too large");
        }
        aux.entries.push_back(std::move(entry));
        sample_offset += static_cast<int64_t>(sample_size);
      }
    }
    result.emplace(traf.start, std::move(aux));
  }
  return result;
}

std::pair<double, double> fragment_timing(const uint8_t *data, size_t total_len, const Box &moof, const Track &primary) {
  for (const auto &traf : read_boxes(data, total_len, moof.payload_start(), moof.end())) {
    if (!traf.is("traf")) continue;
    Box tfhd_box = find_child(data, total_len, traf, "tfhd");
    TfhdInfo tfhd = parse_tfhd(data, tfhd_box, moof.start);
    if (tfhd.track_id != primary.track_id) continue;
    Box tfdt = find_child(data, total_len, traf, "tfdt");
    uint64_t decode_time = read_tfdt_decode_time(data, tfdt);
    uint64_t duration = 0;
    bool has_prev_end = false;
    int64_t prev_end = 0;
    for (const auto &trun : read_boxes(data, total_len, traf.payload_start(), traf.end())) {
      if (!trun.is("trun")) continue;
      Run run = parse_trun(data, trun, tfhd, has_prev_end, prev_end);
      for (uint32_t d : run.sample_durations) duration += d;
      uint64_t run_bytes = 0;
      for (uint32_t sz : run.sample_sizes) run_bytes += sz;
      prev_end = run.data_offset + static_cast<int64_t>(run_bytes);
      has_prev_end = true;
    }
    return {
      static_cast<double>(decode_time) / static_cast<double>(primary.timescale),
      static_cast<double>(duration) / static_cast<double>(primary.timescale),
    };
  }
  throw InvalidRecordingError("media fragment is missing the primary video track");
}

std::vector<uint8_t> patch_trun_data_offset(const uint8_t *data, const Box &box, int32_t delta) {
  std::vector<uint8_t> raw(data + box.start, data + box.end());
  if (fullbox_flags(data, box) & 0x000001u) {
    size_t off_pos = box.header_size + 8;
    int32_t prev = read_be32s(raw.data(), off_pos, raw.size());
    uint32_t patched = static_cast<uint32_t>(prev + delta);
    raw[off_pos + 0] = static_cast<uint8_t>((patched >> 24) & 0xFF);
    raw[off_pos + 1] = static_cast<uint8_t>((patched >> 16) & 0xFF);
    raw[off_pos + 2] = static_cast<uint8_t>((patched >> 8) & 0xFF);
    raw[off_pos + 3] = static_cast<uint8_t>(patched & 0xFF);
  }
  return raw;
}

std::vector<uint8_t> transform_moof(const uint8_t *data, size_t total_len, const Box &moof,
                                    const std::map<size_t, AuxiliaryInfo> &auxiliary) {
  size_t added_size = 0;
  for (const auto &kv : auxiliary) added_size += kv.second.added_size();

  std::vector<uint8_t> payload;
  payload.reserve(moof.size - moof.header_size + added_size);
  for (const auto &nested : read_boxes(data, total_len, moof.payload_start(), moof.end())) {
    if (!nested.is("traf")) {
      append_bytes(payload, data + nested.start, nested.size);
      continue;
    }
    const AuxiliaryInfo &info = auxiliary.at(nested.start);
    std::vector<uint8_t> traf_payload;
    for (const auto &tc : read_boxes(data, total_len, nested.payload_start(), nested.end())) {
      if (tc.is("trun")) {
        auto patched = patch_trun_data_offset(data, tc, static_cast<int32_t>(added_size));
        append_bytes(traf_payload, patched.data(), patched.size());
      } else {
        append_bytes(traf_payload, data + tc.start, tc.size);
      }
    }

    size_t traf_start_in_moof = 8 + payload.size();
    size_t saiz_len = 17 + info.entries.size();
    size_t saio_len = 20;
    size_t senc_start_in_moof = traf_start_in_moof + 8 + traf_payload.size() + saiz_len + saio_len;

    // saiz
    std::vector<uint8_t> saiz_p;
    saiz_p.reserve(9 + info.entries.size());
    for (int i = 0; i < 5; ++i) saiz_p.push_back(0);
    append_be32(saiz_p, static_cast<uint32_t>(info.entries.size()));
    for (const auto &e : info.entries) saiz_p.push_back(static_cast<uint8_t>(e.size()));
    auto saiz = make_box("saiz", saiz_p);

    // saio
    std::vector<uint8_t> saio_p;
    saio_p.reserve(12);
    for (int i = 0; i < 4; ++i) saio_p.push_back(0);
    append_be32(saio_p, 1);
    append_be32(saio_p, static_cast<uint32_t>(senc_start_in_moof + 16));
    auto saio = make_box("saio", saio_p);

    // senc
    std::vector<uint8_t> senc_p;
    append_be32(senc_p, info.subsamples ? 2u : 0u);
    append_be32(senc_p, static_cast<uint32_t>(info.entries.size()));
    for (const auto &e : info.entries) append_bytes(senc_p, e.data(), e.size());
    auto senc = make_box("senc", senc_p);

    append_bytes(traf_payload, saiz.data(), saiz.size());
    append_bytes(traf_payload, saio.data(), saio.size());
    append_bytes(traf_payload, senc.data(), senc.size());
    auto traf_box = make_box("traf", traf_payload);
    append_bytes(payload, traf_box.data(), traf_box.size());
  }

  auto transformed = make_box("moof", payload);
  if (transformed.size() != moof.size + added_size) {
    throw InvalidRecordingError("unexpected CENC moof size");
  }
  return transformed;
}

int64_t recording_start_offset(const uint8_t *data, size_t total_len, const Box &moov) {
  Box udta;
  if (!find_optional_child(data, total_len, moov, "udta", udta)) return 0;
  Box meta;
  if (!find_optional_child(data, total_len, udta, "meta", meta)) return 0;
  if (meta.payload_start() + 4 > meta.end()) return 0;
  auto children = read_boxes(data, total_len, meta.payload_start() + 4, meta.end());
  const Box *keys = nullptr;
  const Box *values = nullptr;
  for (const auto &c : children) {
    if (c.is("keys") && !keys) keys = &c;
    if (c.is("ilst") && !values) values = &c;
  }
  if (!keys || !values) return 0;
  if (keys->payload_start() + 8 > keys->end()) return 0;
  auto names = read_boxes(data, total_len, keys->payload_start() + 8, keys->end());
  static const char kKeyName[] = "ai.asius.startOffsetMs";
  constexpr size_t kKeyNameLen = sizeof(kKeyName) - 1;
  for (const auto &item : read_boxes(data, total_len, values->payload_start(), values->end())) {
    uint32_t raw_idx = (static_cast<uint32_t>(static_cast<uint8_t>(item.type[0])) << 24) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(item.type[1])) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(item.type[2])) << 8) |
                       static_cast<uint32_t>(static_cast<uint8_t>(item.type[3]));
    if (raw_idx == 0 || static_cast<size_t>(raw_idx - 1) >= names.size()) continue;
    const Box &name = names[raw_idx - 1];
    size_t nlen = name.end() - name.payload_start();
    if (nlen != kKeyNameLen || std::memcmp(data + name.payload_start(), kKeyName, kKeyNameLen) != 0) continue;
    Box value = find_child(data, total_len, item, "data");
    if (value.payload_start() + 8 > value.end()) throw InvalidRecordingError("invalid recording start offset");
    std::string text(reinterpret_cast<const char *>(data + value.payload_start() + 8),
                     value.end() - (value.payload_start() + 8));
    char *endp = nullptr;
    errno = 0;
    long long parsed = std::strtoll(text.c_str(), &endp, 10);
    if (errno != 0 || !endp || endp != text.c_str() + text.size() || parsed < 0 || parsed > 90000) {
      throw InvalidRecordingError("invalid recording start offset");
    }
    return static_cast<int64_t>(parsed);
  }
  return 0;
}

std::vector<uint8_t> read_file_bytes(const std::string &path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open " + path + ": " + std::strerror(errno));
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    int err = errno;
    ::close(fd);
    throw std::runtime_error("fstat failed on " + path + ": " + std::strerror(err));
  }
  size_t sz = static_cast<size_t>(st.st_size);
  std::vector<uint8_t> buf(sz);
  size_t got = 0;
  while (got < sz) {
    ssize_t n = ::read(fd, buf.data() + got, sz - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      int err = errno;
      ::close(fd);
      throw std::runtime_error("read failed on " + path + ": " + std::strerror(err));
    }
    if (n == 0) {
      buf.resize(got);
      break;
    }
    got += static_cast<size_t>(n);
  }
  ::close(fd);
  return buf;
}

}  // namespace

std::pair<std::array<uint8_t, 32>, std::array<uint8_t, 16>> derive_cenc_key(
    const uint8_t folder_key[32], const std::string &owner, const std::string &key_id, const std::string &path) {
  std::string salt = "asius-data-cenc-v2:" + owner + ":" + key_id;
  auto key = hkdf_sha256_32(folder_key, 32,
                            reinterpret_cast<const uint8_t *>(salt.data()), salt.size(),
                            reinterpret_cast<const uint8_t *>(path.data()), path.size());
  auto kid_hash = sha256_bytes("asius-data-cenc-kid-v1:" + owner + ":" + key_id + ":" + path);
  std::array<uint8_t, 16> kid{};
  std::memcpy(kid.data(), kid_hash.data(), 16);
  return {key, kid};
}

PackagedMp4 package_mp4_in_memory(const std::string &source_path,
                                  const std::array<uint8_t, 32> *cenc_key,
                                  const std::array<uint8_t, 16> *cenc_kid,
                                  const std::string &owner,
                                  const std::string &path,
                                  const std::string *key_id,
                                  const std::string &signing_key,
                                  const SignStorageFn &sign_fn) {
  bool encrypted = (cenc_key != nullptr && cenc_kid != nullptr);
  if (encrypted != (key_id != nullptr)) {
    throw std::runtime_error("MP4 index key ID does not match its encryption");
  }

  PackagedMp4 out;
  out.clear_buf = read_file_bytes(source_path);
  out.plaintext_length = static_cast<int64_t>(out.clear_buf.size());

  uint8_t *clear = out.clear_buf.data();
  size_t clear_len = out.clear_buf.size();

  auto top_level = recording_boxes(clear, clear_len);
  const Box *moov = nullptr;
  const Box *first_moof = nullptr;
  bool dropped_mfra = false;
  for (const auto &b : top_level) {
    if (b.is("moov") && !moov) moov = &b;
    if (b.is("moof") && !first_moof) first_moof = &b;
    if (b.is("mfra")) dropped_mfra = true;
  }
  if (!moov || !first_moof || moov->start > first_moof->start) {
    throw InvalidRecordingError("input must be a fast-start fragmented MP4");
  }

  std::map<uint32_t, Track> tracks;
  const Track *primary = nullptr;
  for (const auto &b : read_boxes(clear, clear_len, moov->payload_start(), moov->end())) {
    if (!b.is("trak")) continue;
    Track tr;
    if (parse_track(clear, clear_len, b, tr)) {
      uint32_t tid = tr.track_id;
      tracks[tid] = std::move(tr);
    }
  }
  for (const auto &kv : tracks) {
    if (is_video_sample_type(kv.second.sample_type)) {
      primary = &kv.second;
      break;
    }
  }
  if (!primary) {
    throw InvalidRecordingError("MP4 has no supported video track");
  }

  int64_t start_offset_ms = recording_start_offset(clear, clear_len, *moov);
  size_t last_end = top_level.back().end();
  bool same_as_source = !encrypted && !dropped_mfra && last_end == clear_len;

  // Store slice descriptors as either (is_owned=false, offset into clear_buf, len)
  // or (is_owned=true, index into out.owned_boxes, len) so vector reallocation never invalidates pointers!
  struct PartRef {
    bool is_owned = false;
    size_t index_or_offset = 0;
    size_t len = 0;
  };
  std::vector<std::vector<PartRef>> fragment_parts;
  std::vector<JsonVal> fragments;
  std::vector<std::pair<double, double>> timings;

  Sha256Hasher source_hash;
  Sha256Hasher whole_hash;
  Sha256Hasher current_hash;
  std::vector<PartRef> current_parts;
  std::string current_kind = "init";
  int64_t offset = 0;
  int64_t current_length = 0;

  auto add_clear_part = [&](size_t start, size_t len) {
    current_parts.push_back(PartRef{false, start, len});
    current_hash.update(clear + start, len);
    if (!same_as_source) whole_hash.update(clear + start, len);
    current_length += static_cast<int64_t>(len);
  };

  auto add_owned_part = [&](std::vector<uint8_t> &&buf) {
    size_t idx = out.owned_boxes.size();
    size_t len = buf.size();
    current_hash.update(buf.data(), len);
    if (!same_as_source) whole_hash.update(buf.data(), len);
    out.owned_boxes.push_back(std::move(buf));
    current_parts.push_back(PartRef{true, idx, len});
    current_length += static_cast<int64_t>(len);
  };

  auto finish_fragment = [&]() {
    if (current_parts.empty()) return;
    fragment_parts.push_back(std::move(current_parts));
    current_parts.clear();
    auto d = current_hash.finalize();
    current_hash.reset();
    fragments.push_back(JsonVal::object({
      {"kind", current_kind},
      {"offset", offset},
      {"length", current_length},
      {"sha256", b64url_encode(d.data(), d.size())},
    }));
    offset += current_length;
    current_length = 0;
  };

  Aes256CtrCipher ctr_cipher;
  size_t idx = 0;
  while (idx < top_level.size()) {
    const Box &box = top_level[idx];
    source_hash.update(clear + box.start, box.size);
    if (box.is("moof")) {
      if (idx + 1 >= top_level.size() || !top_level[idx + 1].is("mdat")) {
        throw InvalidRecordingError("media fragment is missing its mdat");
      }
      const Box &mdat = top_level[idx + 1];
      source_hash.update(clear + mdat.start, mdat.size);

      std::pair<double, double> timing{0.0, 0.0};
      std::vector<uint8_t> transformed_moof;
      if (encrypted) {
        bool has_timing = false;
        auto aux = fragment_auxiliary_info(clear, clear_len, box, tracks, cenc_key->data(), ctr_cipher, *primary,
                                           has_timing, timing);
        if (!has_timing) throw InvalidRecordingError("media fragment is missing the primary video track");
        transformed_moof = transform_moof(clear, clear_len, box, aux);
      } else {
        timing = fragment_timing(clear, clear_len, box, *primary);
      }
      timings.push_back(timing);
      if (current_kind == "init") {
        finish_fragment();
        current_kind = "media";
      } else {
        finish_fragment();
      }
      if (encrypted) {
        add_owned_part(std::move(transformed_moof));
      } else {
        add_clear_part(box.start, box.size);
      }
      add_clear_part(mdat.start, mdat.size);
      idx += 2;
      continue;
    }

    if (!box.is("mfra")) {
      if (box.is("moov") && encrypted) {
        add_owned_part(transform_moov_box(clear, clear_len, box, cenc_kid->data()));
      } else {
        add_clear_part(box.start, box.size);
      }
    }
    ++idx;
  }

  if (last_end < clear_len) {
    source_hash.update(clear + last_end, clear_len - last_end);
  }
  finish_fragment();
  if (fragment_parts.size() < 2) {
    throw InvalidRecordingError("packaged MP4 has no media fragments");
  }

  auto src_digest = source_hash.finalize();
  out.source_checksum_b64 = b64url_encode(src_digest.data(), src_digest.size());
  std::string payload_checksum = out.source_checksum_b64;
  if (!same_as_source) {
    auto whole_digest = whole_hash.finalize();
    payload_checksum = b64url_encode(whole_digest.data(), whole_digest.size());
  }

  for (size_t i = 0; i < timings.size(); ++i) {
    int64_t time_ms = static_cast<int64_t>(std::llrint(timings[i].first * 1000.0));
    int64_t dur_ms = std::max<int64_t>(1, static_cast<int64_t>(std::llrint(timings[i].second * 1000.0)));
    fragments[i + 1].obj["timeMs"] = JsonVal(time_ms);
    fragments[i + 1].obj["durationMs"] = JsonVal(dur_ms);
  }

  // Shift fragment offsets by kIndexBytes for the signed index box.
  std::vector<JsonVal> shifted_fragments;
  shifted_fragments.reserve(fragments.size());
  for (const auto &frag : fragments) {
    JsonVal copy = frag;
    copy.obj["offset"] = JsonVal(copy.get("offset")->as_int() + static_cast<int64_t>(kIndexBytes));
    shifted_fragments.push_back(std::move(copy));
  }

  JsonVal indexed = JsonVal::object({
    {"v", kStorageProtocolVersion},
    {"alg", encrypted ? "CENC-A256CTR" : "none"},
    {"codec", primary->codec},
    {"startOffsetMs", start_offset_ms},
    {"contentType", "video/mp4; codecs=\"" + primary->codec + "\""},
    {"plaintextLength", static_cast<int64_t>(clear_len)},
    {"storedLength", offset + static_cast<int64_t>(kIndexBytes)},
    {"checksumSha256", payload_checksum},
    {"fragments", JsonVal(std::move(shifted_fragments))},
    {"owner", owner},
    {"path", path},
    {"signingKey", signing_key},
  });
  if (encrypted) {
    indexed.obj["kid"] = JsonVal(b64url_encode(cenc_kid->data(), cenc_kid->size()));
    indexed.obj["keyId"] = JsonVal(*key_id);
  }
  if (last_end < clear_len) {
    indexed.obj["discardedBytes"] = JsonVal(static_cast<int64_t>(clear_len - last_end));
  }

  indexed.obj["signature"] = JsonVal(sign_fn("storage-index", indexed));
  std::string encoded = indexed.dump();
  if (encoded.size() > kIndexBytes - 28) {
    throw std::runtime_error("MP4 index exceeds reserved space");
  }

  out.index_box.assign(kIndexBytes, 0);
  // Header: 4B BE size (65536) + "uuid" + 16B UUID + 4B BE json len + json bytes.
  out.index_box[0] = static_cast<uint8_t>((kIndexBytes >> 24) & 0xFF);
  out.index_box[1] = static_cast<uint8_t>((kIndexBytes >> 16) & 0xFF);
  out.index_box[2] = static_cast<uint8_t>((kIndexBytes >> 8) & 0xFF);
  out.index_box[3] = static_cast<uint8_t>(kIndexBytes & 0xFF);
  std::memcpy(out.index_box.data() + 4, "uuid", 4);
  std::memcpy(out.index_box.data() + 8, kIndexUuid, 16);
  uint32_t elen = static_cast<uint32_t>(encoded.size());
  out.index_box[24] = static_cast<uint8_t>((elen >> 24) & 0xFF);
  out.index_box[25] = static_cast<uint8_t>((elen >> 16) & 0xFF);
  out.index_box[26] = static_cast<uint8_t>((elen >> 8) & 0xFF);
  out.index_box[27] = static_cast<uint8_t>(elen & 0xFF);
  std::memcpy(out.index_box.data() + 28, encoded.data(), encoded.size());

  // Build final flat slice list and whole-file SHA-256 (index_box + fragments).
  Sha256Hasher final_digest;
  out.slices.push_back(PackagedMp4::Slice{out.index_box.data(), out.index_box.size()});
  final_digest.update(out.index_box.data(), out.index_box.size());
  for (const auto &fparts : fragment_parts) {
    for (const auto &ref : fparts) {
      const uint8_t *ptr = ref.is_owned ? out.owned_boxes[ref.index_or_offset].data()
                                        : (out.clear_buf.data() + ref.index_or_offset);
      out.slices.push_back(PackagedMp4::Slice{ptr, ref.len});
      final_digest.update(ptr, ref.len);
    }
  }
  auto fd_hash = final_digest.finalize();
  out.checksum_b64 = b64url_encode(fd_hash.data(), fd_hash.size());
  out.total_size = static_cast<int64_t>(kIndexBytes) + offset;
  out.indexed = std::move(indexed);
  return out;
}

void write_packaged_mp4_to_file(const PackagedMp4 &pkg, const std::string &dest_path) {
  size_t slash = dest_path.rfind('/');
  std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : dest_path.substr(0, slash));
  std::string base = (slash == std::string::npos) ? dest_path : dest_path.substr(slash + 1);
  std::string tmpl = dir + "/." + base + ".XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  int fd = ::mkstemp(buf.data());
  if (fd < 0) {
    throw std::runtime_error("mkstemp failed for " + dest_path + ": " + std::strerror(errno));
  }
  std::string tmp_path(buf.data());
  bool ok = true;
  for (const auto &sl : pkg.slices) {
    size_t off = 0;
    while (off < sl.len) {
      ssize_t n = ::write(fd, sl.ptr + off, sl.len - off);
      if (n < 0) {
        if (errno == EINTR) continue;
        ok = false;
        break;
      }
      off += static_cast<size_t>(n);
    }
    if (!ok) break;
  }
  if (ok && ::fsync(fd) != 0) ok = false;
  ::close(fd);
  if (!ok || ::rename(tmp_path.c_str(), dest_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("Failed writing packaged MP4 to " + dest_path);
  }
}

}  // namespace storage
