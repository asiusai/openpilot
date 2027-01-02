#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "system/loggerd/storage_uploader/json_val.h"

namespace storage {

inline constexpr int kStorageProtocolVersion = 2;
inline constexpr size_t kIndexBytes = 65536;
inline constexpr const char *kIndexUuid = "ASIUS-INDEX-V001";

class InvalidRecordingError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct PackagedMp4 {
  struct Slice {
    const uint8_t *ptr = nullptr;
    size_t len = 0;
  };

  std::vector<uint8_t> clear_buf;
  std::vector<uint8_t> index_box;
  std::vector<std::vector<uint8_t>> owned_boxes;
  std::vector<Slice> slices;
  JsonVal indexed;
  std::string checksum_b64;
  std::string source_checksum_b64;
  int64_t total_size = 0;
  int64_t plaintext_length = 0;
};

using SignStorageFn = std::function<std::string(const std::string &purpose, const JsonVal &doc)>;

// Derive per-file 32-byte CENC AES-256-CTR key and 16-byte KID from the 32-byte folder key.
std::pair<std::array<uint8_t, 32>, std::array<uint8_t, 16>> derive_cenc_key(
    const uint8_t folder_key[32], const std::string &owner, const std::string &key_id, const std::string &path);

// Package, optionally CENC-encrypt in place, sign, and hash a fragmented MP4 in memory.
PackagedMp4 package_mp4_in_memory(const std::string &source_path,
                                  const std::array<uint8_t, 32> *cenc_key,
                                  const std::array<uint8_t, 16> *cenc_kid,
                                  const std::string &owner,
                                  const std::string &path,
                                  const std::string *key_id,
                                  const std::string &signing_key,
                                  const SignStorageFn &sign_fn);

// Atomically write a PackagedMp4 to disk (used by --package-mp4 test mode).
void write_packaged_mp4_to_file(const PackagedMp4 &pkg, const std::string &dest_path);

}  // namespace storage
