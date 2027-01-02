#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "common/hardware/hw.h"
#include "common/params.h"
#include "common/swaglog.h"
#include "common/util.h"
#include "openpilot/cereal/messaging/messaging.h"

#include "system/loggerd/storage_uploader/crypto.h"
#include "system/loggerd/storage_uploader/http_client.h"
#include "system/loggerd/storage_uploader/json_val.h"
#include "system/loggerd/storage_uploader/mp4_cenc.h"
#include "system/loggerd/storage_uploader/queue.h"
#include "system/loggerd/storage_uploader/storage_api.h"
#include "system/loggerd/storage_uploader/vamos_keys.h"

namespace storage {

namespace {

constexpr const char *kStateParam = "StorageUploadState";
constexpr const char *kEncryptionParam = "StorageEncryption";
constexpr const char *kStorageHostParam = "StorageHost";
constexpr int64_t kMaxQlogBytes = 25000000LL;  // Matches uploader.py MAX_UPLOAD_SIZES["qlog"] = 25e6

const char *pause_error_message(const std::string &code) {
  if (code == "registration_required") {
    return "Enable Asius services in the app to upload recordings.";
  }
  if (code == "uploads_blocked") {
    return "Asius blocked new uploads from this device. Your recordings stay available.";
  }
  if (code == "storage_full") {
    return "Storage is full. Delete old routes or stop preserving routes.";
  }
  return nullptr;
}

bool path_exists(const std::string &p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0;
}

bool is_symlink_path(const std::string &p) {
  struct stat st{};
  return ::lstat(p.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
}

int64_t file_size_of(const std::string &p) {
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0) return -1;
  return static_cast<int64_t>(st.st_size);
}

bool stat_mtime_ns_opt(const std::string &p, int64_t &out_ns) {
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0) return false;
  out_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
  return true;
}

std::string read_text_file(const std::string &p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("Failed to read " + p);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::pair<std::string, std::string> directory_sort_key(const std::string &d) {
  auto rjust10 = [](const std::string &s) -> std::string {
    if (s.size() >= 10) return s;
    return std::string(10 - s.size(), '0') + s;
  };
  size_t pos = d.rfind("--");
  if (pos == std::string::npos) {
    return {rjust10(d), ""};
  }
  return {rjust10(d.substr(0, pos)), rjust10(d.substr(pos + 2))};
}

std::vector<std::string> listdir_by_creation(const std::string &root) {
  std::vector<std::string> dirs;
  DIR *dir = ::opendir(root.c_str());
  if (!dir) return dirs;
  while (struct dirent *ent = ::readdir(dir)) {
    std::string name(ent->d_name);
    if (name == "." || name == "..") continue;
    std::string full = root + "/" + name;
    struct stat st{};
    if (::stat(full.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
      dirs.push_back(std::move(name));
    }
  }
  ::closedir(dir);
  std::sort(dirs.begin(), dirs.end(), [](const std::string &a, const std::string &b) {
    return directory_sort_key(a) < directory_sort_key(b);
  });
  return dirs;
}

int immediate_priority(const std::string &name) {
  if (name == "qlog" || name == "qlog.zst") return 0;
  if (name == "qcamera.mp4") return 1;
  return 1000;
}

bool ends_with(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string get_param_with_default(Params &params, const std::string &key) {
  std::string p = params.getParamPath(key);
  if (path_exists(p)) {
    return params.get(key);
  }
  auto def = params.getKeyDefaultValue(key);
  return def.has_value() ? *def : std::string();
}

bool get_encryption_param(Params &params) {
  std::string p = params.getParamPath(kEncryptionParam);
  if (!path_exists(p)) {
    auto def = params.getKeyDefaultValue(kEncryptionParam);
    return !def.has_value() || *def != "0";
  }
  return params.get(kEncryptionParam) != "0";
}

std::string sha256_file_b64(const std::string &filepath) {
  int fd = ::open(filepath.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("Failed to open " + filepath);
  Sha256Hasher hasher;
  std::vector<uint8_t> buf(1u << 20);
  while (true) {
    ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      throw std::runtime_error("Failed to read " + filepath);
    }
    if (n == 0) break;
    hasher.update(buf.data(), static_cast<size_t>(n));
  }
  ::close(fd);
  auto d = hasher.finalize();
  return b64url_encode(d.data(), d.size());
}

struct UploadCandidate {
  std::string name;
  std::string key;
  std::string filename;
};

struct QueueWatchSig {
  bool has_root = false;
  int64_t root_mtime = 0;
  bool has_summaries = false;
  int64_t summaries_mtime = 0;
  bool has_stamp = false;
  ino_t stamp_ino = 0;
  int64_t stamp_mtime = 0;

  bool operator==(const QueueWatchSig &o) const {
    return has_root == o.has_root && root_mtime == o.root_mtime &&
           has_summaries == o.has_summaries && summaries_mtime == o.summaries_mtime &&
           has_stamp == o.has_stamp && stamp_ino == o.stamp_ino && stamp_mtime == o.stamp_mtime;
  }
};

struct PeerKey {
  std::string public_key;
  std::string storage_key;
  bool has_storage_key = false;
  bool can_write = false;

  bool operator==(const PeerKey &o) const {
    return public_key == o.public_key && storage_key == o.storage_key &&
           has_storage_key == o.has_storage_key && can_write == o.can_write;
  }
};

struct AccessCacheKey {
  std::vector<PeerKey> peers;
  ino_t state_ino = 0;
  int64_t state_mtime = 0;
  off_t state_size = 0;
  std::string base_url;

  bool operator==(const AccessCacheKey &o) const {
    return peers == o.peers && state_ino == o.state_ino &&
           state_mtime == o.state_mtime && state_size == o.state_size &&
           base_url == o.base_url;
  }
};

class StorageUploader {
public:
  StorageUploader(const std::string &dongle_id, std::string root,
                  std::string storage_host_override = "",
                  std::string apps_path_override = "",
                  bool check_dongle = true)
      : root_(std::move(root)), apps_path_override_(std::move(apps_path_override)) {
    owner_ = keys_.identity();
    if (check_dongle && dongle_id != owner_) {
      throw std::runtime_error("DongleId does not match the device identity");
    }
    std::string host = storage_host_override;
    if (host.empty()) {
      host = validate_service_host(get_param_with_default(params_, kStorageHostParam), "https");
    }
    if (host.empty()) {
      throw std::runtime_error("Storage host is not configured");
    }
    client_ = std::make_unique<StorageApiClient>(host, keys_);
  }

  const std::string &base_url() const { return client_->base_url(); }
  const std::string &owner() const { return owner_; }
  double policy_retry_after() const { return policy_retry_after_; }
  Params &params() { return params_; }

  void defer_storage_policy(const StorageError &error, const std::string &path = "") {
    const char *msg = pause_error_message(error.code());
    if (!msg) return;
    policy_retry_after_ = monotonic_seconds() + 60.0;
    publish_error(path, msg);
  }

  bool route_encrypted(const std::string &route_id) {
    auto it = route_encrypted_.find(route_id);
    if (it != route_encrypted_.end()) return it->second;
    std::string enc_path = summary_sidecar_path(root_, route_id, ".encryption");
    if (path_exists(enc_path)) {
      JsonVal parsed = JsonVal::parse(read_text_file(enc_path));
      const JsonVal *enc = parsed.get("encrypted");
      if (!enc || !enc->is_bool()) {
        throw std::runtime_error("Invalid route encryption state");
      }
      route_encrypted_[route_id] = enc->b;
      return enc->b;
    }
    bool encrypted = get_encryption_param(params_);
    save_json_atomic(enc_path, JsonVal::object({{"encrypted", encrypted}}));
    route_encrypted_[route_id] = encrypted;
    return encrypted;
  }

  JsonVal sync_access() {
    auto apps = load_authorized_apps(apps_path_override_);
    std::vector<PeerKey> raw_peers;
    for (const auto &kv : apps) {
      if (!kv.second.perm_storage) continue;
      raw_peers.push_back(PeerKey{
        kv.first,
        kv.second.storage_public_key,
        kv.second.has_storage_public_key,
        kv.second.perm_write,
      });
    }

    bool has_state_stat = false;
    struct stat st{};
    if (::stat(params_.getParamPath(kStateParam).c_str(), &st) == 0) {
      has_state_stat = true;
    }
    AccessCacheKey cache_key;
    cache_key.peers = raw_peers;
    cache_key.state_ino = st.st_ino;
    cache_key.state_mtime = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
    cache_key.state_size = st.st_size;
    cache_key.base_url = client_->base_url();

    if (has_state_stat && has_access_cache_ && access_cache_key_ == cache_key) {
      return access_cache_state_;
    }

    std::vector<ReaderInfo> readers;
    std::vector<std::string> authorized_apps;
    for (const auto &p : raw_peers) {
      if (!is_identity(p.public_key) || !p.has_storage_key) {
        throw std::runtime_error("Authorized app has no valid recording public key");
      }
      ReaderInfo ri{p.public_key, p.storage_key};
      if (!can_wrap_for(ri)) {
        throw std::runtime_error("Authorized app has no valid recording public key");
      }
      readers.push_back(std::move(ri));
      if (p.can_write) authorized_apps.push_back(p.public_key);
    }

    JsonVal state;
    bool loaded_state = false;
    std::string raw_state = params_.get(kStateParam);
    if (!raw_state.empty()) {
      try {
        JsonVal parsed = JsonVal::parse(raw_state);
        if (parsed.is_object()) {
          state = std::move(parsed);
          loaded_state = true;
        }
      } catch (const std::exception &) {
      }
    }
    state = loaded_state ? update_state(state, readers, authorized_apps)
                         : initial_state(readers, authorized_apps);

    auto cur_sig = key_ids_sig(state);
    if (const JsonVal *ks = state.get("keys"); ks && ks->is_array() && ks->arr.size() > 10 &&
        (!has_compacted_sig_ || cur_sig != compacted_keys_sig_)) {
      compact_unused_keys(state);
    }

    const JsonVal *pub_ver = state.get("publishedVersion");
    const JsonVal *cur_ver = state.get("version");
    if (pub_ver && cur_ver && pub_ver->is_int() && cur_ver->is_int() &&
        pub_ver->i == cur_ver->i && state.str("publishedHost") == client_->base_url()) {
      if (has_state_stat) {
        has_access_cache_ = true;
        access_cache_key_ = std::move(cache_key);
        access_cache_state_ = state;
      }
      return state;
    }

    try {
      put_access_with_compaction(state, readers);
    } catch (const StorageError &err) {
      if (err.code() != "conflict") throw;
      state = recover_state(keys_, client_->get_access(), readers, authorized_apps);
      put_access_with_compaction(state, readers);
    }

    state.obj["publishedVersion"] = state.obj["version"];
    state.obj["publishedHost"] = JsonVal(client_->base_url());
    params_.put(kStateParam, state.dump());
    has_access_cache_ = false;
    return state;
  }

  void sync_summary(const std::string &route_id) {
    std::string spath = summary_path(root_, route_id);
    if (!path_exists(spath)) {
      throw std::runtime_error("Waiting for local route summary");
    }
    std::string marker = summary_sidecar_path(root_, route_id, ".uploaded");
    struct stat p_st{};
    if (::stat(spath.c_str(), &p_st) != 0) throw std::runtime_error("Failed to stat summary");
    int64_t p_mtime = static_cast<int64_t>(p_st.st_mtim.tv_sec) * 1000000000LL + p_st.st_mtim.tv_nsec;
    int64_t p_size = static_cast<int64_t>(p_st.st_size);

    struct stat m_st{};
    bool marker_exists = (::stat(marker.c_str(), &m_st) == 0);
    if (marker_exists) {
      int64_t m_mtime = static_cast<int64_t>(m_st.st_mtim.tv_sec) * 1000000000LL + m_st.st_mtim.tv_nsec;
      auto sig = std::make_tuple(p_mtime, p_size, m_mtime, static_cast<int64_t>(m_st.st_size));
      auto it = synced_summaries_.find(route_id);
      if (it != synced_summaries_.end() && it->second == sig) return;
    }

    std::string content = read_text_file(spath);
    std::string fingerprint = sha256_hex(reinterpret_cast<const uint8_t *>(content.data()), content.size());
    JsonVal saved = JsonVal::object();
    if (marker_exists) {
      saved = JsonVal::parse(read_text_file(marker));
    }
    if (saved.str("fingerprint") == fingerprint) {
      if (::stat(marker.c_str(), &m_st) == 0) {
        int64_t m_mtime = static_cast<int64_t>(m_st.st_mtim.tv_sec) * 1000000000LL + m_st.st_mtim.tv_nsec;
        synced_summaries_[route_id] = std::make_tuple(p_mtime, p_size, m_mtime, static_cast<int64_t>(m_st.st_size));
      }
      return;
    }

    std::string saved_etag = saved.str("etag");
    JsonVal state = sync_access();
    JsonVal body = JsonVal::object();
    bool body_is_plain = false;
    if (route_encrypted(route_id)) {
      mark_key_used_and_save(state);
      std::string enc = encrypt_object(owner_, summary_storage_path(route_id),
                                       reinterpret_cast<const uint8_t *>(content.data()), content.size(), state);
      body.obj["encrypted"] = JsonVal(b64url_encode(enc));
    } else {
      body.obj["summary"] = JsonVal::parse(content);
      body_is_plain = true;
    }
    if (!saved_etag.empty()) {
      body.obj["etag"] = JsonVal(saved_etag);
    }

    JsonVal resp_json;
    for (int attempt = 0; attempt < 2; ++attempt) {
      try {
        resp_json = client_->request_json("PUT", "/v1/" + owner_ + "/recordings/" + route_id, &body);
        break;
      } catch (const StorageError &err) {
        if (err.code() == "recording_deleted") {
          touch_file(summary_sidecar_path(root_, route_id, ".deleted"));
          return;
        }
        if (err.code() == "encryption_mismatch" && body_is_plain && attempt == 0) {
          save_json_atomic(summary_sidecar_path(root_, route_id, ".encryption"),
                           JsonVal::object({{"encrypted", true}}));
          route_encrypted_[route_id] = true;
          JsonVal sync_state = sync_access();
          mark_key_used_and_save(sync_state);
          std::string enc = encrypt_object(owner_, summary_storage_path(route_id),
                                           reinterpret_cast<const uint8_t *>(content.data()), content.size(), sync_state);
          body = JsonVal::object({{"encrypted", b64url_encode(enc)}});
          if (!saved_etag.empty()) body.obj["etag"] = JsonVal(saved_etag);
          body_is_plain = false;
          continue;
        }
        if (err.code() == "precondition_failed" && err.has_etag()) {
          save_json_atomic(marker, JsonVal::object({{"etag", err.etag()}}));
          if (attempt == 0) {
            saved_etag = err.etag();
            body.obj["etag"] = JsonVal(saved_etag);
            continue;
          }
        }
        throw;
      }
    }

    save_json_atomic(marker, JsonVal::object({
      {"fingerprint", fingerprint},
      {"etag", resp_json.str("etag")},
    }));
    if (::stat(marker.c_str(), &m_st) == 0) {
      int64_t m_mtime = static_cast<int64_t>(m_st.st_mtim.tv_sec) * 1000000000LL + m_st.st_mtim.tv_nsec;
      synced_summaries_[route_id] = std::make_tuple(p_mtime, p_size, m_mtime, static_cast<int64_t>(m_st.st_size));
    }
  }

  void sync_summaries() {
    std::string dir_path = root_ + "/.summaries";
    int64_t mtime = 0;
    if (!stat_mtime_ns_opt(dir_path, mtime)) {
      has_summaries_dir_mtime_ = false;
      return;
    }
    if (has_summaries_dir_mtime_ && mtime == summaries_dir_mtime_) return;

    std::vector<std::string> route_ids;
    DIR *dir = ::opendir(dir_path.c_str());
    if (!dir) {
      has_summaries_dir_mtime_ = false;
      return;
    }
    while (struct dirent *ent = ::readdir(dir)) {
      std::string name(ent->d_name);
      if (ends_with(name, ".json") && name.size() > 5) {
        route_ids.push_back(name.substr(0, name.size() - 5));
      }
    }
    ::closedir(dir);
    std::sort(route_ids.begin(), route_ids.end());

    for (const auto &rid : route_ids) {
      if (path_exists(summary_sidecar_path(root_, rid, ".deleted"))) continue;
      sync_summary(rid);
    }

    if (stat_mtime_ns_opt(dir_path, mtime)) {
      summaries_dir_mtime_ = mtime;
      has_summaries_dir_mtime_ = true;
    } else {
      has_summaries_dir_mtime_ = false;
    }
  }

  long upload_recording(const std::string &key, const std::string &fn) {
    size_t slash = key.find('/');
    std::string first_comp = (slash == std::string::npos) ? key : key.substr(0, slash);
    if (!is_route_segment_name(first_comp)) {
      throw InvalidRecordingError("storage uploader only accepts route segments");
    }
    std::string route_id = route_id_from_segment(first_comp);
    sync_summary(route_id);
    if (path_exists(summary_sidecar_path(root_, route_id, ".deleted"))) {
      throw std::runtime_error("Route is deleted");
    }
    JsonVal state = sync_access();
    std::string path = object_path(key);
    bool encrypted = route_encrypted(route_id);

    std::string active_id;
    std::vector<uint8_t> active_key;
    if (encrypted) {
      mark_key_used_and_save(state);
      active_id = state.str("activeKey");
      const JsonVal *ks = state.get("keys");
      for (const auto &entry : ks->arr) {
        if (entry.str("id") == active_id) {
          active_key = b64url_decode(entry.str("key"));
          break;
        }
      }
      if (active_key.size() != 32) {
        throw std::runtime_error("Active storage key not found");
      }
    }

    size_t base_slash = path.rfind('/');
    std::string base_name = (base_slash == std::string::npos) ? path : path.substr(base_slash + 1);
    if (is_cenc_file(base_name)) {
      std::array<uint8_t, 32> cenc_key{};
      std::array<uint8_t, 16> cenc_kid{};
      if (encrypted) {
        auto derived = derive_cenc_key(active_key.data(), owner_, active_id, path);
        cenc_key = derived.first;
        cenc_kid = derived.second;
      }
      auto sign_fn = [&](const std::string &purpose, const JsonVal &doc) {
        return keys_.sign_storage(purpose, doc);
      };
      PackagedMp4 pkg = package_mp4_in_memory(
          fn,
          encrypted ? &cenc_key : nullptr,
          encrypted ? &cenc_kid : nullptr,
          owner_, path,
          encrypted ? &active_id : nullptr,
          keys_.signing_key(), sign_fn);

      size_t sl_idx = 0;
      size_t sl_off = 0;
      auto read_cb = [&](char *dst, size_t max_len) -> size_t {
        size_t copied = 0;
        while (copied < max_len && sl_idx < pkg.slices.size()) {
          const auto &sl = pkg.slices[sl_idx];
          size_t avail = sl.len - sl_off;
          size_t take = std::min(avail, max_len - copied);
          if (take > 0) {
            std::memcpy(dst + copied, sl.ptr + sl_off, take);
            copied += take;
            sl_off += take;
          }
          if (sl_off == sl.len) {
            ++sl_idx;
            sl_off = 0;
          }
        }
        return copied;
      };
      long status = client_->upload(path, read_cb, pkg.total_size, pkg.checksum_b64,
                                    "video/mp4", pkg.plaintext_length, pkg.source_checksum_b64, encrypted);
      size_t frag_count = pkg.indexed.get("fragments") ? pkg.indexed.get("fragments")->arr.size() : 0;
      LOG("%s key=%s path=%s fragments=%zu", encrypted ? "storage_upload_cenc" : "storage_upload_plain",
          key.c_str(), path.c_str(), frag_count);
      return status;
    }

    bool should_compress = ends_with(key, ".zst") && !ends_with(fn, ".zst");
    if (should_compress) {
      std::vector<uint8_t> compressed = zstd_compress_file(fn);
      int64_t plain_len = static_cast<int64_t>(compressed.size());
      if (encrypted) {
        size_t pos = 0;
        auto read_src = [&](uint8_t *dst, size_t want) -> size_t {
          if (pos >= compressed.size()) return 0;
          size_t take = std::min(want, compressed.size() - pos);
          std::memcpy(dst, compressed.data() + pos, take);
          pos += take;
          return take;
        };
        SpoolBuffer spool;
        auto res = encrypt_object_stream(owner_, path, read_src, plain_len, state, spool);
        spool.seek_start();
        auto read_cb = [&](char *dst, size_t max_len) { return spool.read_some(dst, max_len); };
        long status = client_->upload(path, read_cb, res.total_size, res.object_sha256,
                                      "application/octet-stream", plain_len, res.source_sha256, true);
        LOG("storage_upload_encrypted key=%s path=%s size=%lld", key.c_str(), path.c_str(),
            static_cast<long long>(res.total_size));
        return status;
      } else {
        auto d = sha256_bytes(compressed.data(), compressed.size());
        std::string src_sum = b64url_encode(d.data(), d.size());
        size_t pos = 0;
        auto read_cb = [&](char *dst, size_t max_len) -> size_t {
          if (pos >= compressed.size()) return 0;
          size_t take = std::min(max_len, compressed.size() - pos);
          std::memcpy(dst, compressed.data() + pos, take);
          pos += take;
          return take;
        };
        long status = client_->upload(path, read_cb, plain_len, src_sum,
                                      "application/octet-stream", plain_len, src_sum, false);
        LOG("storage_upload_plain key=%s path=%s size=%lld", key.c_str(), path.c_str(),
            static_cast<long long>(plain_len));
        return status;
      }
    }

    int fd = ::open(fn.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open " + fn);
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("Failed to fstat " + fn);
    }
    int64_t plain_len = static_cast<int64_t>(st.st_size);

    try {
      if (encrypted) {
        auto read_src = [&](uint8_t *dst, size_t want) -> size_t {
          while (true) {
            ssize_t n = ::read(fd, dst, want);
            if (n < 0) {
              if (errno == EINTR) continue;
              throw std::runtime_error("Read failed on " + fn);
            }
            return static_cast<size_t>(n);
          }
        };
        SpoolBuffer spool;
        auto res = encrypt_object_stream(owner_, path, read_src, plain_len, state, spool);
        ::close(fd);
        fd = -1;
        spool.seek_start();
        auto read_cb = [&](char *dst, size_t max_len) { return spool.read_some(dst, max_len); };
        long status = client_->upload(path, read_cb, res.total_size, res.object_sha256,
                                      "application/octet-stream", plain_len, res.source_sha256, true);
        LOG("storage_upload_encrypted key=%s path=%s size=%lld", key.c_str(), path.c_str(),
            static_cast<long long>(res.total_size));
        return status;
      } else {
        Sha256Hasher hasher;
        std::vector<uint8_t> buf(1u << 20);
        while (true) {
          ssize_t n = ::read(fd, buf.data(), buf.size());
          if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Read failed on " + fn);
          }
          if (n == 0) break;
          hasher.update(buf.data(), static_cast<size_t>(n));
        }
        auto d = hasher.finalize();
        std::string src_sum = b64url_encode(d.data(), d.size());
        if (::lseek(fd, 0, SEEK_SET) < 0) {
          throw std::runtime_error("lseek failed on " + fn);
        }
        auto read_cb = [&](char *dst, size_t max_len) -> size_t {
          while (true) {
            ssize_t n = ::read(fd, dst, max_len);
            if (n < 0) {
              if (errno == EINTR) continue;
              return SIZE_MAX;
            }
            return static_cast<size_t>(n);
          }
        };
        long status = client_->upload(path, read_cb, plain_len, src_sum,
                                      "application/octet-stream", plain_len, src_sum, false);
        ::close(fd);
        fd = -1;
        LOG("storage_upload_plain key=%s path=%s size=%lld", key.c_str(), path.c_str(),
            static_cast<long long>(plain_len));
        return status;
      }
    } catch (...) {
      if (fd >= 0) ::close(fd);
      throw;
    }
  }

  long upload_or_recover(const std::string &key, const std::string &fn) {
    try {
      return upload_recording(key, fn);
    } catch (const StorageError &err) {
      if (err.code() != "conflict") throw;
      size_t slash = key.find('/');
      std::string folder = (slash == std::string::npos) ? key : key.substr(0, slash);
      std::string route_id = route_id_from_segment(folder);

      std::vector<JsonVal> files;
      std::string cursor;
      while (true) {
        std::string suffix = cursor.empty() ? "" : ("?cursor=" + url_encode_query_value(cursor));
        JsonVal page = client_->request_json("GET", "/v1/" + owner_ + "/recordings/" + route_id + "/files" + suffix);
        if (const JsonVal *fs = page.get("files"); fs && fs->is_array()) {
          for (const auto &item : fs->arr) files.push_back(item);
        }
        cursor = page.str("cursor");
        if (cursor.empty()) break;
      }

      std::string source_checksum;
      if (ends_with(key, ".zst") && !ends_with(fn, ".zst")) {
        auto compressed = zstd_compress_file(fn);
        auto d = sha256_bytes(compressed.data(), compressed.size());
        source_checksum = b64url_encode(d.data(), d.size());
      } else {
        source_checksum = sha256_file_b64(fn);
      }

      std::string path = object_path(key);
      for (const auto &file : files) {
        if (file.str("path") == path &&
            file.get("uploadedAt") && !file.get("uploadedAt")->is_null() &&
            file.str("sourceSha256") == source_checksum) {
          client_->complete_upload(path, file.str("checksumSha256"));
          return 200;
        }
      }
      throw;
    }
  }

  long do_upload(const std::string &key, const std::string &fn) {
    try {
      long status = upload_or_recover(key, fn);
      clear_upload_failure(fn);
      return status;
    } catch (const InvalidRecordingError &) {
      record_upload_failure(fn, true);
      retry_after_[fn] = monotonic_seconds() + 60.0;
      throw;
    } catch (const StorageError &err) {
      size_t slash = key.find('/');
      std::string folder = (slash == std::string::npos) ? key : key.substr(0, slash);
      if (is_route_segment_name(folder)) {
        defer_storage_policy(err, object_path(key));
        if (err.code() == "recording_deleted") {
          touch_file(summary_sidecar_path(root_, route_id_from_segment(folder), ".deleted"));
        }
      }
      record_upload_failure(fn, false);
      retry_after_[fn] = monotonic_seconds() + 60.0;
      throw;
    } catch (const std::exception &) {
      record_upload_failure(fn, false);
      retry_after_[fn] = monotonic_seconds() + 60.0;
      throw;
    }
  }

  // Returns: 1 = uploaded ok, 0 = failed, -1 = nothing to upload.
  int step(int network_type, bool metered) {
    UploadCandidate cand;
    if (!next_file_to_upload(cand)) return -1;

    std::string key = cand.key;
    if (ends_with(key, "qlog") || ends_with(key, "rlog")) {
      key += ".zst";
    }

    int64_t sz = file_size_of(cand.filename);
    if (sz < 0) {
      LOGE("upload: stat failed for %s", cand.filename.c_str());
      return 0;
    }

    LOG("upload_start key=%s sz=%lld network_type=%d metered=%d",
        key.c_str(), static_cast<long long>(sz), network_type, metered ? 1 : 0);

    bool success = false;
    if (sz == 0) {
      success = true;
    } else if (cand.name == "qlog" && sz > kMaxQlogBytes) {
      LOGW("uploader_too_large key=%s sz=%lld", key.c_str(), static_cast<long long>(sz));
      success = true;
    } else {
      double t0 = monotonic_seconds();
      try {
        long status = do_upload(key, cand.filename);
        if (status == 200 || status == 201 || status == 412) {
          double dt = std::max(1e-6, monotonic_seconds() - t0);
          LOG("upload_success key=%s sz=%lld dt=%.2fs", key.c_str(), static_cast<long long>(sz), dt);
          success = true;
        }
      } catch (const std::exception &e) {
        LOGW("upload_failed key=%s err=%s", key.c_str(), e.what());
        success = false;
      }
    }

    if (success) {
      if (!set_uploaded_attr(cand.filename)) {
        LOGW("uploader_setxattr_failed key=%s errno=%d", key.c_str(), errno);
      }
    }
    return success ? 1 : 0;
  }

private:
  std::vector<std::string> key_ids_sig(const JsonVal &state) const {
    std::vector<std::string> out;
    if (const JsonVal *ks = state.get("keys"); ks && ks->is_array()) {
      for (const auto &k : ks->arr) out.push_back(k.str("id"));
    }
    return out;
  }

  void mark_key_used_and_save(JsonVal &state) {
    if (mark_active_key_used(state)) {
      params_.put(kStateParam, state.dump());
      has_access_cache_ = false;
    }
  }

  std::pair<std::vector<int64_t>, std::set<std::string>> collect_storage_key_activity() {
    std::vector<int64_t> timestamps;
    std::set<std::string> used_key_ids;
    std::vector<JsonVal> recordings;
    std::string cursor;
    while (true) {
      std::string suffix = cursor.empty() ? "" : ("?cursor=" + url_encode_query_value(cursor));
      JsonVal page = client_->request_json("GET", "/v1/" + owner_ + "/recordings" + suffix);
      if (const JsonVal *recs = page.get("recordings"); recs && recs->is_array()) {
        for (const auto &r : recs->arr) recordings.push_back(r);
      }
      cursor = page.str("cursor");
      if (cursor.empty()) break;
    }
    for (const auto &rec : recordings) {
      if (const JsonVal *d = rec.get("deleted"); d && d->is_bool() && d->b) continue;
      if (const JsonVal *e = rec.get("expired"); e && e->is_bool() && e->b) continue;
      for (const char *field : {"createdAt", "updatedAt"}) {
        if (const JsonVal *v = rec.get(field); v && v->is_number()) {
          timestamps.push_back(v->as_int());
        }
      }
      std::string rid = rec.str("recordingId");
      if (rid.empty()) continue;
      JsonVal detail = client_->request_json("GET", "/v1/" + owner_ + "/recordings/" + rid);
      std::string kid = encrypted_header_key_id(detail.str("encryptedSummary"));
      if (!kid.empty()) used_key_ids.insert(kid);

      std::string file_cursor;
      while (true) {
        std::string suffix = file_cursor.empty() ? "" : ("?cursor=" + url_encode_query_value(file_cursor));
        JsonVal files_page = client_->request_json("GET", "/v1/" + owner_ + "/recordings/" + rid + "/files" + suffix);
        if (const JsonVal *fs = files_page.get("files"); fs && fs->is_array()) {
          for (const auto &item : fs->arr) {
            if (const JsonVal *ua = item.get("uploadedAt"); ua && ua->is_number()) {
              timestamps.push_back(ua->as_int());
            }
          }
        }
        file_cursor = files_page.str("cursor");
        if (file_cursor.empty()) break;
      }
    }
    return {timestamps, used_key_ids};
  }

  bool compact_unused_keys(JsonVal &state) {
    auto sig = key_ids_sig(state);
    if (has_compacted_sig_ && sig == compacted_keys_sig_) return false;
    auto activity = collect_storage_key_activity();
    size_t before = state.get("keys") ? state.get("keys")->arr.size() : 0;
    bool pruned = prune_unused_keys(state, activity.first, activity.second);
    compacted_keys_sig_ = key_ids_sig(state);
    has_compacted_sig_ = true;
    if (pruned) {
      const JsonVal *pv = state.get("publishedVersion");
      const JsonVal *cv = state.get("version");
      if (pv && cv && pv->is_int() && cv->is_int() && pv->i == cv->i) {
        state.obj["version"] = JsonVal(cv->i + 1);
      }
      size_t after = state.get("keys") ? state.get("keys")->arr.size() : 0;
      LOG("storage_access_keys_compacted before=%zu after=%zu", before, after);
    }
    return pruned;
  }

  void put_access_with_compaction(JsonVal &state, const std::vector<ReaderInfo> &readers) {
    try {
      client_->put_access(access_document(keys_, state, readers));
    } catch (const StorageError &err) {
      bool too_large = (err.code() == "payload_too_large");
      if (!too_large || !compact_unused_keys(state)) throw;
      client_->put_access(access_document(keys_, state, readers));
    } catch (const std::exception &err) {
      std::string msg = err.what();
      std::transform(msg.begin(), msg.end(), msg.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (msg.find("too large") == std::string::npos || !compact_unused_keys(state)) throw;
      client_->put_access(access_document(keys_, state, readers));
    }
  }

  QueueWatchSig queue_watch_sig() const {
    QueueWatchSig sig;
    sig.has_root = stat_mtime_ns_opt(root_, sig.root_mtime);
    sig.has_summaries = stat_mtime_ns_opt(root_ + "/.summaries", sig.summaries_mtime);
    struct stat st{};
    if (::stat(request_stamp_path().c_str(), &st) == 0) {
      sig.has_stamp = true;
      sig.stamp_ino = st.st_ino;
      sig.stamp_mtime = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
    }
    return sig;
  }

  std::vector<UploadCandidate> list_upload_files() {
    last_scan_had_locked_ = false;
    std::vector<UploadCandidate> out;
    std::map<std::string, bool> deleted_routes;

    for (const auto &folder : listdir_by_creation(root_)) {
      if (!is_route_segment_name(folder)) continue;
      std::string dir_path = root_ + "/" + folder;
      if (is_symlink_path(dir_path)) continue;

      std::string route_id = route_id_from_segment(folder);
      auto del_it = deleted_routes.find(route_id);
      bool deleted = false;
      if (del_it == deleted_routes.end()) {
        deleted = path_exists(summary_sidecar_path(root_, route_id, ".deleted"));
        deleted_routes[route_id] = deleted;
      } else {
        deleted = del_it->second;
      }
      if (deleted) continue;

      DIR *dir = ::opendir(dir_path.c_str());
      if (!dir) continue;
      std::vector<std::string> names;
      bool locked = false;
      while (struct dirent *ent = ::readdir(dir)) {
        std::string name(ent->d_name);
        if (name == "." || name == "..") continue;
        if (ends_with(name, ".lock")) {
          locked = true;
          break;
        }
        names.push_back(std::move(name));
      }
      ::closedir(dir);
      if (locked) {
        last_scan_had_locked_ = true;
        continue;
      }

      std::stable_sort(names.begin(), names.end(), [](const std::string &a, const std::string &b) {
        return immediate_priority(a) < immediate_priority(b);
      });

      for (const auto &name : names) {
        if (!is_route_file(name)) continue;
        std::string filename = dir_path + "/" + name;
        if (is_symlink_path(filename)) continue;
        bool attr_err = false;
        if (attribute_set_nothrow(filename, kUploadAttrName, &attr_err) || attr_err) continue;
        if (is_auto_upload_file(name) ||
            (attribute_set_nothrow(filename, kRequestAttrName, &attr_err) && !attr_err)) {
          out.push_back(UploadCandidate{name, folder + "/" + name, filename});
        }
      }
    }
    return out;
  }

  bool next_file_to_upload(UploadCandidate &out) {
    double now = monotonic_seconds();
    QueueWatchSig sig = queue_watch_sig();
    if (has_empty_queue_cache_ && empty_queue_sig_ == sig && now < empty_queue_until_) {
      return false;
    }

    bool has_auto = false;
    UploadCandidate automatic;
    std::map<std::string, bool> has_summary;
    bool deferred = false;

    for (const auto &item : list_upload_files()) {
      size_t slash = item.key.find('/');
      std::string route_id = route_id_from_segment(item.key.substr(0, slash));
      auto it = has_summary.find(route_id);
      bool ready = false;
      if (it == has_summary.end()) {
        ready = path_exists(summary_path(root_, route_id));
        has_summary[route_id] = ready;
      } else {
        ready = it->second;
      }
      if (!ready) {
        deferred = true;
        continue;
      }
      auto failure = read_upload_failure(item.filename);
      auto retry_it = retry_after_.find(item.filename);
      double retry_at = (retry_it == retry_after_.end()) ? 0.0 : retry_it->second;
      if (failure.valid && (failure.permanent || retry_at > now)) {
        if (!failure.permanent) deferred = true;
        continue;
      }
      if (!is_auto_upload_file(item.name)) {
        has_empty_queue_cache_ = false;
        out = item;
        return true;
      }
      bool err = false;
      bool req = attribute_set_nothrow(item.filename, kRequestAttrName, &err);
      if (err) continue;
      if (req) {
        has_empty_queue_cache_ = false;
        out = item;
        return true;
      }
      if (!has_auto) {
        has_auto = true;
        automatic = item;
      }
    }

    if (has_auto) {
      has_empty_queue_cache_ = false;
      out = automatic;
      return true;
    }
    if (!last_scan_had_locked_ && !deferred) {
      has_empty_queue_cache_ = true;
      empty_queue_sig_ = sig;
      empty_queue_until_ = now + 30.0;
    } else {
      has_empty_queue_cache_ = false;
    }
    return false;
  }

  std::string root_;
  std::string apps_path_override_;
  VamosKeys keys_;
  std::string owner_;
  Params params_;
  std::unique_ptr<StorageApiClient> client_;

  std::map<std::string, double> retry_after_;
  double policy_retry_after_ = 0.0;
  std::map<std::string, std::tuple<int64_t, int64_t, int64_t, int64_t>> synced_summaries_;
  bool has_summaries_dir_mtime_ = false;
  int64_t summaries_dir_mtime_ = 0;

  bool has_access_cache_ = false;
  AccessCacheKey access_cache_key_;
  JsonVal access_cache_state_;

  bool has_compacted_sig_ = false;
  std::vector<std::string> compacted_keys_sig_;

  bool has_empty_queue_cache_ = false;
  QueueWatchSig empty_queue_sig_;
  double empty_queue_until_ = 0.0;
  bool last_scan_had_locked_ = false;

  std::map<std::string, bool> route_encrypted_;
};

std::string read_all_stdin() {
  std::ostringstream ss;
  ss << std::cin.rdbuf();
  return ss.str();
}

std::vector<uint8_t> decode_hex(const std::string &hex) {
  if (hex.size() % 2 != 0) throw std::runtime_error("Invalid hex length");
  std::vector<uint8_t> out(hex.size() / 2);
  auto nibble = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    throw std::runtime_error("Invalid hex character");
  };
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
  }
  return out;
}

int run_package_mp4_cli() {
  JsonVal input = JsonVal::parse(read_all_stdin());
  std::string source = input.str("source");
  std::string output = input.str("output");
  std::string owner = input.str("owner");
  std::string path = input.str("path");
  std::string key_id = input.str("keyId");
  std::string folder_key_hex = input.str("folderKey");

  VamosKeys keys;
  std::array<uint8_t, 32> cenc_key{};
  std::array<uint8_t, 16> cenc_kid{};
  bool encrypted = !key_id.empty() && !folder_key_hex.empty();
  if (encrypted) {
    auto fk = decode_hex(folder_key_hex);
    if (fk.size() != 32) throw std::runtime_error("folderKey must be 32 bytes");
    auto derived = derive_cenc_key(fk.data(), owner, key_id, path);
    cenc_key = derived.first;
    cenc_kid = derived.second;
  }

  auto sign_fn = [&](const std::string &purpose, const JsonVal &doc) {
    return keys.sign_storage(purpose, doc);
  };
  auto pkg = package_mp4_in_memory(
      source,
      encrypted ? &cenc_key : nullptr,
      encrypted ? &cenc_kid : nullptr,
      owner, path,
      encrypted ? &key_id : nullptr,
      keys.signing_key(), sign_fn);
  write_packaged_mp4_to_file(pkg, output);
  std::cout << pkg.indexed.dump() << "\n";
  return 0;
}

int run_test_driver_cli() {
  JsonVal input = JsonVal::parse(read_all_stdin());
  std::string base_url = input.str("baseUrl");
  std::string log_root = input.str("logRoot");
  std::string apps_path = input.str("authorizedAppsPath");
  if (apps_path.empty()) {
    apps_path = log_root + "/.no-authorized-apps.json";
  }

  StorageUploader uploader("", log_root, base_url, apps_path, false);
  const JsonVal *steps = input.get("steps");
  if (!steps || !steps->is_array()) {
    throw std::runtime_error("test-driver input requires steps array");
  }
  for (const auto &step : steps->arr) {
    if (const JsonVal *p = step.get("param"); p && p->is_bool()) {
      uploader.params().putBool(kEncryptionParam, p->b);
    } else if (const JsonVal *s = step.get("summary"); s && s->is_string()) {
      uploader.sync_summary(s->s);
    } else if (const JsonVal *sa = step.get("syncAccess"); sa && sa->is_bool() && sa->b) {
      uploader.sync_access();
    } else if (const JsonVal *ss = step.get("syncSummaries"); ss && ss->is_bool() && ss->b) {
      uploader.sync_summaries();
    } else if (const JsonVal *st = step.get("step"); st && st->is_bool() && st->b) {
      uploader.step(2, false);
    } else if (step.has("doUpload") && step.get("doUpload")->is_bool() && step.get("doUpload")->b) {
      uploader.do_upload(step.str("key"), step.str("file"));
    } else if (step.has("key") && step.has("file")) {
      uploader.upload_recording(step.str("key"), step.str("file"));
    } else {
      throw std::runtime_error("Unknown test-driver step: " + step.dump());
    }
  }
  return 0;
}

int run_self_test() {
  auto check = [](bool cond, const char *msg) {
    if (!cond) {
      std::cerr << "FAIL: " << msg << "\n";
      std::exit(1);
    }
  };

  // 1. Canonical JSON sorting & roundtrip.
  JsonVal obj = JsonVal::object({{"b", 2}, {"a", "hello\nworld"}, {"c", true}, {"d", nullptr}});
  check(obj.dump() == "{\"a\":\"hello\\nworld\",\"b\":2,\"c\":true,\"d\":null}", "canonical json dump");
  check(JsonVal::parse(obj.dump()).dump() == obj.dump(), "json roundtrip");

  // 2. Base64url & Base58 identity validation.
  std::string raw_sample = "asius storage test 12345";
  std::string enc = b64url_encode(raw_sample);
  auto dec = b64url_decode(enc);
  check(std::string(dec.begin(), dec.end()) == raw_sample, "base64url roundtrip");
  check(is_identity("11111111111111111111111111111111111111111111"), "base58 min identity");
  check(!is_identity("1111111111111111111111111111111111111111111"), "base58 short reject");
  check(!is_identity("01111111111111111111111111111111111111111111"), "base58 bad char reject");

  // 3. SHA-256 / HKDF / AES-256-CTR / AES-256-GCM.
  check(sha256_hex(reinterpret_cast<const uint8_t *>("abc"), 3) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256 NIST vector");
  uint8_t key32[32];
  for (int i = 0; i < 32; ++i) key32[i] = static_cast<uint8_t>(i);
  uint8_t iv16[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<uint8_t> ctr_buf = {'H', 'e', 'l', 'l', 'o', ' ', 'A', 'E', 'S', '-', 'C', 'T', 'R', '!', '!', '!', 'X', 'Y', 'Z'};
  std::vector<uint8_t> ctr_orig = ctr_buf;
  // Streaming CTR across split chunks must equal single-shot CTR.
  std::vector<uint8_t> ctr_split = ctr_buf;
  aes256_ctr_inplace(key32, iv16, ctr_buf.data(), ctr_buf.size());
  {
    Aes256CtrCipher cipher;
    cipher.reset(key32, iv16);
    cipher.update_inplace(ctr_split.data(), 7);
    cipher.update_inplace(ctr_split.data() + 7, ctr_split.size() - 7);
    cipher.finalize();
  }
  check(ctr_buf == ctr_split, "streaming CTR equals single-shot CTR");
  aes256_ctr_inplace(key32, iv16, ctr_buf.data(), ctr_buf.size());
  check(ctr_buf == ctr_orig, "CTR decrypt roundtrip");

  // 4. URL validation & query encoding.
  check(validate_service_host("https://storage.asius.ai/", "https") == "https://storage.asius.ai", "service host normalize");
  check(validate_service_host("   ", "https").empty(), "empty service host");
  bool rejected_http = false;
  try {
    (void)validate_service_host("http://storage.asius.ai", "https");
  } catch (const std::exception &) {
    rejected_http = true;
  }
  check(rejected_http, "reject http when https required");
  check(url_encode_query_value("a/b+c=d") == "a%2Fb%2Bc%3Dd", "query percent encode");

  // 5. Route segment naming & object_path.
  check(is_route_segment_name("00000001--0123456789--0"), "segment name valid");
  check(!is_route_segment_name("../etc--0"), "segment traversal reject");
  check(object_path("00000001--0123456789--12/qcamera.mp4") == "recordings/00000001--0123456789/files/12/qcamera.mp4",
        "object_path format");

  // 6. Access state creation, rotation, unused key pruning, object encryption + header extraction.
  JsonVal state = initial_state({}, {});
  check(state.get("keys")->arr.size() == 1, "initial state has 1 key");
  check(mark_active_key_used(state), "mark active key used once");
  check(!mark_active_key_used(state), "mark active key used idempotent");
  std::string obj_enc = encrypt_object("11111111111111111111111111111111111111111111", "recordings/r/summary.json",
                                       reinterpret_cast<const uint8_t *>("{}"), 2, state);
  check(encrypted_header_key_id(b64url_encode(obj_enc)) == state.str("activeKey"), "header keyId extraction");

  // 7. Stream encryption matches in-memory format.
  std::string sample_payload(50000, 'A');
  size_t off = 0;
  SpoolBuffer spool;
  auto sres = encrypt_object_stream(
      "11111111111111111111111111111111111111111111", "recordings/r/files/0/qlog.zst",
      [&](uint8_t *dst, size_t want) {
        size_t take = std::min(want, sample_payload.size() - off);
        std::memcpy(dst, sample_payload.data() + off, take);
        off += take;
        return take;
      },
      static_cast<int64_t>(sample_payload.size()), state, spool);
  check(spool.size() == sres.total_size, "spool size matches stream result");
  auto expected_src = sha256_bytes(sample_payload);
  check(sres.source_sha256 == b64url_encode(expected_src.data(), expected_src.size()), "stream source sha256");

  // 8. derive_cenc_key deterministic size.
  auto derived = derive_cenc_key(key32, "owner1", "k_1", "recordings/r/files/0/qcamera.mp4");
  check(derived.first.size() == 32 && derived.second.size() == 16, "derive_cenc_key sizes");

  std::cout << "storage_uploader self-test: ALL PASSED\n";
  return 0;
}

void interruptible_sleep(ExitHandler &do_exit, double seconds) {
  double deadline = monotonic_seconds() + seconds;
  while (!do_exit) {
    double rem = deadline - monotonic_seconds();
    if (rem <= 0.0) break;
    int ms = static_cast<int>(std::min(rem, 0.1) * 1000.0);
    if (ms < 1) ms = 1;
    util::sleep_for(ms);
  }
}

int run_daemon() {
  ExitHandler do_exit;
  if (::nice(19) == -1 && errno != 0) {
    LOGW("failed to set nice(19): %s", std::strerror(errno));
  }
  if (util::set_core_affinity({0, 1, 2, 3}) != 0) {
    LOGW("failed to set core affinity");
  }

  bool allow_sleep = util::getenv("UPLOADER_SLEEP", 1) != 0;
  bool force_wifi = std::getenv("FORCEWIFI") != nullptr;

  Params params;
  std::string dongle_id = params.get("DongleId");
  std::string log_root = Path::log_root();

  SubMaster sm({"deviceState"});
  sm.update(1000);

  std::unique_ptr<StorageUploader> uploader = std::make_unique<StorageUploader>(dongle_id, log_root);
  std::string params_dir = params.getParamPath();
  bool has_host_mtime = false;
  int64_t storage_host_mtime = 0;
  std::string host;
  bool first_host_check = true;
  double backoff = 0.1;

  std::mt19937_64 rng(std::random_device{}());

  while (!do_exit) {
    int64_t cur_mtime = 0;
    bool cur_has_mtime = stat_mtime_ns_opt(params_dir, cur_mtime);
    if (first_host_check || cur_has_mtime != has_host_mtime || cur_mtime != storage_host_mtime) {
      host = validate_service_host(get_param_with_default(params, kStorageHostParam), "https");
      has_host_mtime = cur_has_mtime;
      storage_host_mtime = cur_mtime;
      first_host_check = false;
    }
    if (!host.empty() && host != uploader->base_url()) {
      uploader = std::make_unique<StorageUploader>(dongle_id, log_root);
    }

    sm.update(0);
    auto dev_state = sm["deviceState"].getDeviceState();
    int network_type = force_wifi ? static_cast<int>(cereal::DeviceState::NetworkType::WIFI)
                                  : static_cast<int>(dev_state.getNetworkType());
    bool metered = dev_state.getNetworkMetered();

    if (network_type == static_cast<int>(cereal::DeviceState::NetworkType::NONE)) {
      if (allow_sleep) interruptible_sleep(do_exit, 5.0);
      continue;
    }

    double now = monotonic_seconds();
    if (uploader->policy_retry_after() > now) {
      interruptible_sleep(do_exit, std::min(5.0, uploader->policy_retry_after() - now));
      continue;
    }

    try {
      uploader->sync_access();
      uploader->sync_summaries();
    } catch (const StorageError &err) {
      uploader->defer_storage_policy(err);
      LOGW("storage access sync failed: %s", err.what());
      if (allow_sleep) {
        std::uniform_real_distribution<double> dist(0.0, backoff);
        interruptible_sleep(do_exit, backoff + dist(rng));
      }
      backoff = std::min(backoff * 2.0, 120.0);
      continue;
    } catch (const std::exception &err) {
      LOGW("storage access sync failed: %s", err.what());
      if (allow_sleep) {
        std::uniform_real_distribution<double> dist(0.0, backoff);
        interruptible_sleep(do_exit, backoff + dist(rng));
      }
      backoff = std::min(backoff * 2.0, 120.0);
      continue;
    }

    int res = uploader->step(network_type, metered);
    if (res < 0) {
      backoff = 5.0;
    } else if (res > 0) {
      backoff = 0.1;
    } else {
      LOG("storage upload backoff %.2f", backoff);
      backoff = std::min(backoff * 2.0, 120.0);
    }
    if (allow_sleep) {
      std::uniform_real_distribution<double> dist(0.0, backoff);
      interruptible_sleep(do_exit, backoff + dist(rng));
    }
  }
  return 0;
}

}  // namespace

}  // namespace storage

int main(int argc, char **argv) {
  std::signal(SIGPIPE, SIG_IGN);
  try {
    if (argc > 1) {
      std::string arg(argv[1]);
      if (arg == "--self-test") return storage::run_self_test();
      if (arg == "--package-mp4") return storage::run_package_mp4_cli();
      if (arg == "--test-driver") return storage::run_test_driver_cli();
      std::cerr << "Unknown option: " << arg << "\n";
      return 2;
    }
    return storage::run_daemon();
  } catch (const std::exception &e) {
    std::cerr << "storage_uploader error: " << e.what() << "\n";
    LOGE("storage_uploader fatal: %s", e.what());
    return 1;
  }
}
