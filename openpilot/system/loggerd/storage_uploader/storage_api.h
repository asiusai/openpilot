#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "system/loggerd/storage_uploader/http_client.h"
#include "system/loggerd/storage_uploader/json_val.h"
#include "system/loggerd/storage_uploader/vamos_keys.h"

namespace storage {

inline constexpr const char *kGrantAlgorithm = "XWING-HKDF-SHA384-A256GCM";
inline constexpr const char *kEncryptionMagic = "ASIUSDATA2\n";
inline constexpr size_t kEncryptionMagicLen = 11;
inline constexpr const char *kNoEncryption = "none";

struct ReaderInfo {
  std::string public_key;
  std::string storage_public_key;
};

class StorageError : public std::runtime_error {
public:
  StorageError(long http_status, const std::string &response_body);

  long status() const { return status_; }
  const std::string &code() const { return code_; }
  bool has_etag() const { return has_etag_; }
  const std::string &etag() const { return etag_; }

private:
  long status_ = 0;
  std::string code_;
  bool has_etag_ = false;
  std::string etag_;
};

// Bounded spool buffer (in-memory up to 1 MiB, else unlinked temporary file).
class SpoolBuffer {
public:
  SpoolBuffer() = default;
  ~SpoolBuffer();
  SpoolBuffer(SpoolBuffer &&other) noexcept;
  SpoolBuffer &operator=(SpoolBuffer &&other) noexcept;
  SpoolBuffer(const SpoolBuffer &) = delete;
  SpoolBuffer &operator=(const SpoolBuffer &) = delete;

  void write_all(const uint8_t *data, size_t len);
  void seek_start();
  size_t read_some(char *dst, size_t max_len);
  int64_t size() const { return total_size_; }

private:
  void spill_to_file();

  static constexpr size_t kSpillThreshold = 1u << 20;
  std::vector<uint8_t> mem_;
  size_t mem_pos_ = 0;
  int fd_ = -1;
  int64_t total_size_ = 0;
};

bool can_wrap_for(const ReaderInfo &reader);

JsonVal wrap_folder_key(const std::string &owner, const std::string &key_id,
                        const ReaderInfo &recipient, const uint8_t folder_key[32]);

JsonVal access_document(VamosKeys &signer, const JsonVal &state, const std::vector<ReaderInfo> &readers);

JsonVal recover_state(VamosKeys &signer, const JsonVal &document,
                      const std::vector<ReaderInfo> &readers,
                      const std::vector<std::string> &authorized_apps);

JsonVal initial_state(const std::vector<ReaderInfo> &readers,
                      const std::vector<std::string> &authorized_apps);

bool mark_active_key_used(JsonVal &state);

std::string encrypted_header_key_id(const std::string &encoded_b64);

bool prune_unused_keys(JsonVal &state, const std::vector<int64_t> &activity_timestamps,
                       const std::set<std::string> &used_key_ids, int64_t margin_ms = 300000);

JsonVal update_state(const JsonVal &state, const std::vector<ReaderInfo> &readers,
                     const std::vector<std::string> &authorized_apps);

std::string encrypt_object(const std::string &owner, const std::string &path,
                           const uint8_t *plaintext, size_t plaintext_len, const JsonVal &state);

struct StreamEncryptResult {
  std::string source_sha256;
  std::string object_sha256;
  int64_t total_size = 0;
};

StreamEncryptResult encrypt_object_stream(const std::string &owner, const std::string &path,
                                          const std::function<size_t(uint8_t *, size_t)> &read_src,
                                          int64_t plaintext_length, const JsonVal &state,
                                          SpoolBuffer &dest);

class StorageApiClient {
public:
  StorageApiClient(std::string base_url, VamosKeys &keys);

  const std::string &base_url() const { return base_url_; }
  const std::string &owner() const { return owner_; }

  HttpResponse request_raw(const std::string &method, const std::string &path, const JsonVal *body = nullptr);
  JsonVal request_json(const std::string &method, const std::string &path, const JsonVal *body = nullptr);

  void put_access(const JsonVal &document);
  JsonVal get_access();

  JsonVal register_upload(const std::string &path, const std::string &content_type,
                          int64_t content_length, int64_t plaintext_length,
                          const std::string &checksum, const std::string &source_checksum,
                          bool encryption);

  HttpResponse complete_upload(const std::string &path, const std::string &checksum);

  long upload(const std::string &path,
              const std::function<size_t(char *, size_t)> &read_cb,
              int64_t content_length,
              const std::string &checksum,
              const std::string &content_type,
              int64_t plaintext_length,
              const std::string &source_checksum,
              bool encryption);

private:
  std::string base_url_;
  VamosKeys &keys_;
  std::string owner_;
  HttpClient http_;
};

}  // namespace storage
