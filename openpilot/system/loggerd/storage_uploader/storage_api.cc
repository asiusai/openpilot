#include "system/loggerd/storage_uploader/storage_api.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <unistd.h>

#include "system/loggerd/storage_uploader/crypto.h"
#include "system/loggerd/storage_uploader/mp4_cenc.h"
#include "system/loggerd/storage_uploader/queue.h"

namespace storage {

namespace {

std::string parse_storage_error_code(const std::string &body, bool &has_etag, std::string &etag) {
  has_etag = false;
  etag.clear();
  try {
    JsonVal parsed = JsonVal::parse(body);
    const JsonVal *err = parsed.get("error");
    if (err && err->is_object()) {
      const JsonVal *code = err->get("code");
      if (code && code->is_string()) {
        if (const JsonVal *et = err->get("etag"); et && et->is_string() && !et->s.empty()) {
          has_etag = true;
          etag = et->s;
        }
        return code->s;
      }
    }
  } catch (const std::exception &) {
  }
  return "internal";
}

std::string new_key_id() {
  uint8_t rnd[18];
  random_bytes(rnd, sizeof(rnd));
  return "k_" + b64url_encode(rnd, sizeof(rnd));
}

JsonVal sorted_unique_strings(const std::vector<std::string> &items) {
  std::set<std::string> uniq(items.begin(), items.end());
  std::vector<JsonVal> out;
  out.reserve(uniq.size());
  for (const auto &s : uniq) out.emplace_back(s);
  return JsonVal(std::move(out));
}

JsonVal readers_to_json(const std::vector<ReaderInfo> &readers) {
  std::vector<JsonVal> arr;
  arr.reserve(readers.size());
  for (const auto &r : readers) {
    arr.push_back(JsonVal::object({
      {"publicKey", r.public_key},
      {"storagePublicKey", r.storage_public_key},
    }));
  }
  return JsonVal(std::move(arr));
}

const JsonVal &find_active_key_entry(const JsonVal &state) {
  std::string active_id = state.str("activeKey");
  const JsonVal *keys = state.get("keys");
  if (!keys || !keys->is_array()) {
    throw std::runtime_error("Storage state has no keys");
  }
  for (const auto &entry : keys->arr) {
    if (entry.str("id") == active_id) return entry;
  }
  throw std::runtime_error("Active storage key not found");
}

}  // namespace

StorageError::StorageError(long http_status, const std::string &response_body)
    : std::runtime_error(""), status_(http_status) {
  code_ = parse_storage_error_code(response_body, has_etag_, etag_);
  static_cast<std::runtime_error &>(*this) = std::runtime_error("Storage request failed: " + code_);
}

SpoolBuffer::~SpoolBuffer() {
  if (fd_ >= 0) ::close(fd_);
}

SpoolBuffer::SpoolBuffer(SpoolBuffer &&other) noexcept
    : mem_(std::move(other.mem_)), mem_pos_(other.mem_pos_), fd_(other.fd_), total_size_(other.total_size_) {
  other.fd_ = -1;
  other.mem_pos_ = 0;
  other.total_size_ = 0;
}

SpoolBuffer &SpoolBuffer::operator=(SpoolBuffer &&other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) ::close(fd_);
    mem_ = std::move(other.mem_);
    mem_pos_ = other.mem_pos_;
    fd_ = other.fd_;
    total_size_ = other.total_size_;
    other.fd_ = -1;
    other.mem_pos_ = 0;
    other.total_size_ = 0;
  }
  return *this;
}

void SpoolBuffer::spill_to_file() {
  const char *tmp_env = std::getenv("TMPDIR");
  std::string dir = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/tmp");
  std::string tmpl = dir + "/asius-upload-spool-XXXXXX";
  std::vector<char> path(tmpl.begin(), tmpl.end());
  path.push_back('\0');
  int fd = ::mkstemp(path.data());
  if (fd < 0) {
    throw std::runtime_error(std::string("mkstemp failed for upload spool: ") + std::strerror(errno));
  }
  ::unlink(path.data());
  size_t off = 0;
  while (off < mem_.size()) {
    ssize_t n = ::write(fd, mem_.data() + off, mem_.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      int err = errno;
      ::close(fd);
      throw std::runtime_error(std::string("Spool write failed: ") + std::strerror(err));
    }
    off += static_cast<size_t>(n);
  }
  mem_.clear();
  mem_.shrink_to_fit();
  fd_ = fd;
}

void SpoolBuffer::write_all(const uint8_t *data, size_t len) {
  if (len == 0) return;
  if (fd_ < 0 && mem_.size() + len <= kSpillThreshold) {
    mem_.insert(mem_.end(), data, data + len);
    total_size_ += static_cast<int64_t>(len);
    return;
  }
  if (fd_ < 0) spill_to_file();
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd_, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("Spool write failed: ") + std::strerror(errno));
    }
    off += static_cast<size_t>(n);
  }
  total_size_ += static_cast<int64_t>(len);
}

void SpoolBuffer::seek_start() {
  if (fd_ >= 0) {
    if (::lseek(fd_, 0, SEEK_SET) < 0) {
      throw std::runtime_error(std::string("Spool lseek failed: ") + std::strerror(errno));
    }
  } else {
    mem_pos_ = 0;
  }
}

size_t SpoolBuffer::read_some(char *dst, size_t max_len) {
  if (fd_ >= 0) {
    while (true) {
      ssize_t n = ::read(fd_, dst, max_len);
      if (n < 0) {
        if (errno == EINTR) continue;
        return SIZE_MAX;
      }
      return static_cast<size_t>(n);
    }
  }
  if (mem_pos_ >= mem_.size()) return 0;
  size_t avail = mem_.size() - mem_pos_;
  size_t take = std::min(avail, max_len);
  std::memcpy(dst, mem_.data() + mem_pos_, take);
  mem_pos_ += take;
  return take;
}

bool can_wrap_for(const ReaderInfo &reader) {
  return xwing_public_key_valid(reader.storage_public_key);
}

JsonVal wrap_folder_key(const std::string &owner, const std::string &key_id,
                        const ReaderInfo &recipient, const uint8_t folder_key[32]) {
  auto pk_bytes = b64url_decode(recipient.storage_public_key);
  auto kem = xwing_encapsulate(pk_bytes.data(), pk_bytes.size());
  uint8_t iv[12];
  random_bytes(iv, sizeof(iv));
  JsonVal aad = JsonVal::object({
    {"v", kStorageProtocolVersion},
    {"alg", kGrantAlgorithm},
    {"from", owner},
    {"to", recipient.public_key},
    {"owner", owner},
    {"keyId", key_id},
    {"kem", b64url_encode(kem.second)},
    {"iv", b64url_encode(iv, sizeof(iv))},
  });
  std::string salt = "asius-data-access-xwing-v1:" + owner + ":" + key_id;
  std::string info = owner + ":" + recipient.public_key;
  auto wrap_key = hkdf_sha384_32(kem.first.data(), kem.first.size(),
                                 reinterpret_cast<const uint8_t *>(salt.data()), salt.size(),
                                 reinterpret_cast<const uint8_t *>(info.data()), info.size());
  std::string aad_bytes = aad.dump();
  auto ct = aes256_gcm_encrypt(wrap_key.data(), iv,
                               reinterpret_cast<const uint8_t *>(aad_bytes.data()), aad_bytes.size(),
                               folder_key, 32);

  JsonVal grant = aad;
  grant.obj.erase("owner");
  grant.obj["ciphertext"] = JsonVal(b64url_encode(ct));
  return grant;
}

JsonVal access_document(VamosKeys &signer, const JsonVal &state, const std::vector<ReaderInfo> &readers) {
  auto pub = signer.public_keys();
  const std::string &owner = pub.identity;

  // Deduplicate recipients by publicKey while keeping insertion order (last wins, matching Python dict comprehension).
  std::vector<ReaderInfo> all_readers = readers;
  all_readers.push_back(ReaderInfo{owner, pub.storage_key});
  std::map<std::string, size_t> key_index;
  std::vector<ReaderInfo> recipients;
  for (const auto &r : all_readers) {
    auto it = key_index.find(r.public_key);
    if (it == key_index.end()) {
      key_index[r.public_key] = recipients.size();
      recipients.push_back(r);
    } else {
      recipients[it->second] = r;
    }
  }

  std::vector<JsonVal> keys_arr;
  const JsonVal *state_keys = state.get("keys");
  if (!state_keys || !state_keys->is_array()) {
    throw std::runtime_error("Storage state has no keys");
  }
  for (const auto &entry : state_keys->arr) {
    std::string entry_id = entry.str("id");
    auto raw_key = b64url_decode(entry.str("key"));
    if (raw_key.size() != 32) throw std::runtime_error("Invalid folder key length");
    std::vector<JsonVal> grants;
    grants.reserve(recipients.size());
    for (const auto &recipient : recipients) {
      grants.push_back(wrap_folder_key(owner, entry_id, recipient, raw_key.data()));
    }
    keys_arr.push_back(JsonVal::object({
      {"id", entry_id},
      {"createdAt", entry.get("createdAt") ? entry.get("createdAt")->as_int() : int64_t(0)},
      {"grants", JsonVal(std::move(grants))},
    }));
  }

  JsonVal auth_apps = JsonVal::array();
  if (const JsonVal *aa = state.get("authorizedApps"); aa && aa->is_array()) {
    auth_apps = *aa;
  }

  JsonVal doc = JsonVal::object({
    {"v", kStorageProtocolVersion},
    {"owner", owner},
    {"signingKey", pub.signing_key},
    {"version", state.get("version") ? state.get("version")->as_int() : int64_t(1)},
    {"updatedAt", wall_time_ms()},
    {"activeKey", state.str("activeKey")},
    {"authorizedApps", std::move(auth_apps)},
    {"keys", JsonVal(std::move(keys_arr))},
  });
  doc.obj["signature"] = JsonVal(signer.sign_storage("storage-access", doc));
  return doc;
}

JsonVal recover_state(VamosKeys &signer, const JsonVal &document,
                      const std::vector<ReaderInfo> &readers,
                      const std::vector<std::string> &authorized_apps) {
  auto pub = signer.public_keys();
  const std::string &owner = pub.identity;

  const JsonVal *ver = document.get("v");
  if (!ver || !ver->is_int() || ver->i != kStorageProtocolVersion ||
      document.str("owner") != owner || document.str("signingKey") != pub.signing_key) {
    throw std::runtime_error("access document owner mismatch");
  }

  JsonVal unsigned_doc = document;
  unsigned_doc.obj.erase("signature");
  std::string sig_b64 = document.str("signature");
  if (sig_b64.empty()) throw std::runtime_error("access document missing signature");

  auto pk_bytes = b64url_decode(pub.signing_key);
  auto sig_bytes = b64url_decode(sig_b64);
  std::string canon = unsigned_doc.dump();
  if (!mldsa65_verify(pk_bytes.data(), pk_bytes.size(),
                      reinterpret_cast<const uint8_t *>(canon.data()), canon.size(),
                      sig_bytes.data(), sig_bytes.size())) {
    throw std::runtime_error("access document signature verification failed");
  }

  const JsonVal *doc_keys = document.get("keys");
  if (!doc_keys || !doc_keys->is_array()) {
    throw std::runtime_error("access document missing keys");
  }
  std::string doc_active = document.str("activeKey");

  std::vector<JsonVal> recovered;
  std::set<std::string> recovered_ids;
  std::set<std::string> prev_active_recipients;

  for (const auto &entry : doc_keys->arr) {
    std::string eid = entry.str("id");
    const JsonVal *grants = entry.get("grants");
    if (!grants || !grants->is_array()) throw std::runtime_error("access key missing grants");

    const JsonVal *owner_grant = nullptr;
    for (const auto &g : grants->arr) {
      std::string to = g.str("to");
      if (eid == doc_active && !to.empty() && to != owner) {
        prev_active_recipients.insert(to);
      }
      if (to == owner && !owner_grant) {
        owner_grant = &g;
      }
    }
    if (!owner_grant) throw std::runtime_error("Missing owner recording grant");
    const JsonVal *gv = owner_grant->get("v");
    if (!gv || !gv->is_int() || gv->i != kStorageProtocolVersion ||
        owner_grant->str("alg") != kGrantAlgorithm ||
        owner_grant->str("from") != owner ||
        owner_grant->str("keyId") != eid) {
      throw std::runtime_error("Invalid recording grant");
    }
    auto folder_key = signer.unwrap_recording_key(eid, *owner_grant);
    recovered.push_back(JsonVal::object({
      {"id", eid},
      {"createdAt", entry.get("createdAt") ? entry.get("createdAt")->as_int() : int64_t(0)},
      {"key", b64url_encode(folder_key)},
    }));
    recovered_ids.insert(eid);
  }

  std::set<std::string> cur_recipients;
  for (const auto &r : readers) cur_recipients.insert(r.public_key);

  bool removed_reader = false;
  for (const auto &prev : prev_active_recipients) {
    if (cur_recipients.find(prev) == cur_recipients.end()) {
      removed_reader = true;
      break;
    }
  }

  std::string active_key = doc_active;
  if (removed_reader || recovered_ids.find(active_key) == recovered_ids.end()) {
    active_key = new_key_id();
    uint8_t new_k[32];
    random_bytes(new_k, sizeof(new_k));
    recovered.push_back(JsonVal::object({
      {"id", active_key},
      {"createdAt", wall_time_ms()},
      {"key", b64url_encode(new_k, sizeof(new_k))},
      {"used", false},
    }));
  }

  int64_t doc_version = document.get("version") ? document.get("version")->as_int() : 0;
  return JsonVal::object({
    {"version", doc_version + 1},
    {"grantAlgorithm", kGrantAlgorithm},
    {"activeKey", active_key},
    {"readers", readers_to_json(readers)},
    {"authorizedApps", sorted_unique_strings(authorized_apps)},
    {"keys", JsonVal(std::move(recovered))},
  });
}

JsonVal initial_state(const std::vector<ReaderInfo> &readers,
                      const std::vector<std::string> &authorized_apps) {
  std::string key_id = new_key_id();
  uint8_t key_bytes[32];
  random_bytes(key_bytes, sizeof(key_bytes));
  std::vector<JsonVal> keys;
  keys.push_back(JsonVal::object({
    {"id", key_id},
    {"createdAt", wall_time_ms()},
    {"key", b64url_encode(key_bytes, sizeof(key_bytes))},
    {"used", false},
  }));
  return JsonVal::object({
    {"version", int64_t(1)},
    {"grantAlgorithm", kGrantAlgorithm},
    {"activeKey", key_id},
    {"readers", readers_to_json(readers)},
    {"authorizedApps", sorted_unique_strings(authorized_apps)},
    {"keys", JsonVal(std::move(keys))},
  });
}

bool mark_active_key_used(JsonVal &state) {
  if (!state.is_object()) return false;
  std::string active_id = state.str("activeKey");
  auto it = state.obj.find("keys");
  if (it == state.obj.end() || !it->second.is_array()) return false;
  for (auto &entry : it->second.arr) {
    if (entry.str("id") == active_id) {
      const JsonVal *used = entry.get("used");
      if (used && used->is_bool() && !used->b) {
        entry.obj["used"] = JsonVal(true);
        return true;
      }
      return false;
    }
  }
  return false;
}

std::string encrypted_header_key_id(const std::string &encoded_b64) {
  if (encoded_b64.empty()) return "";
  try {
    auto raw = b64url_decode(encoded_b64);
    if (raw.size() < kEncryptionMagicLen + 4) return "";
    if (std::memcmp(raw.data(), kEncryptionMagic, kEncryptionMagicLen) != 0) return "";
    size_t start = kEncryptionMagicLen;
    uint32_t hlen = (static_cast<uint32_t>(raw[start]) << 24) |
                    (static_cast<uint32_t>(raw[start + 1]) << 16) |
                    (static_cast<uint32_t>(raw[start + 2]) << 8) |
                    static_cast<uint32_t>(raw[start + 3]);
    if (start + 4 + hlen > raw.size()) return "";
    std::string hdr_str(reinterpret_cast<const char *>(raw.data() + start + 4), hlen);
    JsonVal hdr = JsonVal::parse(hdr_str);
    return hdr.str("keyId");
  } catch (const std::exception &) {
    return "";
  }
}

bool prune_unused_keys(JsonVal &state, const std::vector<int64_t> &activity_timestamps,
                       const std::set<std::string> &used_key_ids, int64_t margin_ms) {
  auto it = state.obj.find("keys");
  if (it == state.obj.end() || !it->second.is_array()) return false;
  const auto &keys = it->second.arr;
  std::string active_id = state.str("activeKey");

  std::vector<JsonVal> kept;
  kept.reserve(keys.size());
  for (size_t idx = 0; idx < keys.size(); ++idx) {
    const auto &entry = keys[idx];
    std::string kid = entry.str("id");
    if (kid == active_id || used_key_ids.count(kid) > 0) {
      kept.push_back(entry);
      continue;
    }
    if (const JsonVal *used = entry.get("used"); used && used->is_bool() && !used->b) {
      continue;
    }
    if (idx + 1 >= keys.size()) {
      kept.push_back(entry);
      continue;
    }
    const JsonVal *c_val = entry.get("createdAt");
    const JsonVal *nc_val = keys[idx + 1].get("createdAt");
    if (!c_val || !c_val->is_number() || !nc_val || !nc_val->is_number()) {
      kept.push_back(entry);
      continue;
    }
    double created = c_val->as_double();
    double next_created = nc_val->as_double();
    if (next_created < created) {
      kept.push_back(entry);
      continue;
    }
    double start_ms = created - static_cast<double>(margin_ms);
    double end_ms = next_created + static_cast<double>(margin_ms);
    bool overlaps = false;
    for (int64_t ts : activity_timestamps) {
      double dts = static_cast<double>(ts);
      if (dts >= start_ms && dts <= end_ms) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) kept.push_back(entry);
  }
  if (kept.size() == keys.size()) return false;
  it->second.arr = std::move(kept);
  return true;
}

JsonVal update_state(const JsonVal &state, const std::vector<ReaderInfo> &readers,
                     const std::vector<std::string> &authorized_apps) {
  std::set<std::pair<std::string, std::string>> previous;
  if (const JsonVal *pr = state.get("readers"); pr && pr->is_array()) {
    for (const auto &r : pr->arr) {
      previous.emplace(r.str("publicKey"), r.str("storagePublicKey"));
    }
  }
  std::set<std::pair<std::string, std::string>> current;
  for (const auto &r : readers) {
    current.emplace(r.public_key, r.storage_public_key);
  }
  JsonVal apps_json = sorted_unique_strings(authorized_apps);

  bool same_apps = false;
  if (const JsonVal *pa = state.get("authorizedApps"); pa && pa->is_array() && pa->arr.size() == apps_json.arr.size()) {
    same_apps = true;
    for (size_t i = 0; i < pa->arr.size(); ++i) {
      if (!pa->arr[i].is_string() || pa->arr[i].s != apps_json.arr[i].s) {
        same_apps = false;
        break;
      }
    }
  }
  if (previous == current && same_apps && state.str("grantAlgorithm") == kGrantAlgorithm) {
    return state;
  }

  JsonVal next = state;
  int64_t ver = next.get("version") ? next.get("version")->as_int() : 0;
  next.obj["version"] = JsonVal(ver + 1);
  next.obj["grantAlgorithm"] = JsonVal(kGrantAlgorithm);
  next.obj["readers"] = readers_to_json(readers);
  next.obj["authorizedApps"] = std::move(apps_json);

  bool removed = false;
  for (const auto &p : previous) {
    if (current.find(p) == current.end()) {
      removed = true;
      break;
    }
  }
  if (removed) {
    std::string prev_active = next.str("activeKey");
    auto &keys_arr = next.obj["keys"].arr;
    bool prev_unused = false;
    for (const auto &entry : keys_arr) {
      if (entry.str("id") == prev_active) {
        const JsonVal *u = entry.get("used");
        if (u && u->is_bool() && !u->b) prev_unused = true;
        break;
      }
    }
    if (prev_unused) {
      keys_arr.erase(std::remove_if(keys_arr.begin(), keys_arr.end(),
                                    [&](const JsonVal &e) { return e.str("id") == prev_active; }),
                     keys_arr.end());
    }
    std::string kid = new_key_id();
    uint8_t kb[32];
    random_bytes(kb, sizeof(kb));
    next.obj["activeKey"] = JsonVal(kid);
    keys_arr.push_back(JsonVal::object({
      {"id", kid},
      {"createdAt", wall_time_ms()},
      {"key", b64url_encode(kb, sizeof(kb))},
      {"used", false},
    }));
  }
  return next;
}

std::string encrypt_object(const std::string &owner, const std::string &path,
                           const uint8_t *plaintext, size_t plaintext_len, const JsonVal &state) {
  const JsonVal &active = find_active_key_entry(state);
  std::string key_id = active.str("id");
  auto folder_key = b64url_decode(active.str("key"));
  if (folder_key.size() != 32) throw std::runtime_error("Invalid folder key length");

  uint8_t iv[12];
  random_bytes(iv, sizeof(iv));
  JsonVal header = JsonVal::object({
    {"v", kStorageProtocolVersion},
    {"alg", "HKDF-SHA256-A256GCM"},
    {"owner", owner},
    {"path", path},
    {"keyId", key_id},
    {"iv", b64url_encode(iv, sizeof(iv))},
    {"plaintextLength", static_cast<int64_t>(plaintext_len)},
  });
  std::string encoded_header = header.dump();
  std::string salt = "asius-data-object-v1:" + owner + ":" + key_id;
  auto obj_key = hkdf_sha256_32(folder_key.data(), folder_key.size(),
                                reinterpret_cast<const uint8_t *>(salt.data()), salt.size(),
                                reinterpret_cast<const uint8_t *>(path.data()), path.size());
  auto ct = aes256_gcm_encrypt(obj_key.data(), iv,
                               reinterpret_cast<const uint8_t *>(encoded_header.data()), encoded_header.size(),
                               plaintext, plaintext_len);

  std::string out;
  out.reserve(kEncryptionMagicLen + 4 + encoded_header.size() + ct.size());
  out.append(kEncryptionMagic, kEncryptionMagicLen);
  uint32_t hlen = static_cast<uint32_t>(encoded_header.size());
  out.push_back(static_cast<char>((hlen >> 24) & 0xFF));
  out.push_back(static_cast<char>((hlen >> 16) & 0xFF));
  out.push_back(static_cast<char>((hlen >> 8) & 0xFF));
  out.push_back(static_cast<char>(hlen & 0xFF));
  out.append(encoded_header);
  out.append(reinterpret_cast<const char *>(ct.data()), ct.size());
  return out;
}

StreamEncryptResult encrypt_object_stream(const std::string &owner, const std::string &path,
                                          const std::function<size_t(uint8_t *, size_t)> &read_src,
                                          int64_t plaintext_length, const JsonVal &state,
                                          SpoolBuffer &dest) {
  const JsonVal &active = find_active_key_entry(state);
  std::string key_id = active.str("id");
  auto folder_key = b64url_decode(active.str("key"));
  if (folder_key.size() != 32) throw std::runtime_error("Invalid folder key length");

  uint8_t iv[12];
  random_bytes(iv, sizeof(iv));
  JsonVal header = JsonVal::object({
    {"v", kStorageProtocolVersion},
    {"alg", "HKDF-SHA256-A256GCM"},
    {"owner", owner},
    {"path", path},
    {"keyId", key_id},
    {"iv", b64url_encode(iv, sizeof(iv))},
    {"plaintextLength", plaintext_length},
  });
  std::string encoded_header = header.dump();
  std::string salt = "asius-data-object-v1:" + owner + ":" + key_id;
  auto obj_key = hkdf_sha256_32(folder_key.data(), folder_key.size(),
                                reinterpret_cast<const uint8_t *>(salt.data()), salt.size(),
                                reinterpret_cast<const uint8_t *>(path.data()), path.size());

  std::vector<uint8_t> prefix;
  prefix.reserve(kEncryptionMagicLen + 4 + encoded_header.size());
  prefix.insert(prefix.end(), kEncryptionMagic, kEncryptionMagic + kEncryptionMagicLen);
  uint32_t hlen = static_cast<uint32_t>(encoded_header.size());
  prefix.push_back(static_cast<uint8_t>((hlen >> 24) & 0xFF));
  prefix.push_back(static_cast<uint8_t>((hlen >> 16) & 0xFF));
  prefix.push_back(static_cast<uint8_t>((hlen >> 8) & 0xFF));
  prefix.push_back(static_cast<uint8_t>(hlen & 0xFF));
  prefix.insert(prefix.end(), encoded_header.begin(), encoded_header.end());

  Sha256Hasher source_hash;
  Sha256Hasher object_hash;
  dest.write_all(prefix.data(), prefix.size());
  object_hash.update(prefix.data(), prefix.size());

  Aes256GcmEncryptor enc(obj_key.data(), iv,
                         reinterpret_cast<const uint8_t *>(encoded_header.data()), encoded_header.size());

  constexpr size_t kChunkSize = 1u << 20;
  std::vector<uint8_t> plain_chunk(kChunkSize);
  std::vector<uint8_t> enc_chunk;
  int64_t remaining = plaintext_length;
  while (remaining > 0) {
    size_t want = static_cast<size_t>(std::min<int64_t>(kChunkSize, remaining));
    size_t got = read_src(plain_chunk.data(), want);
    if (got == 0) {
      throw std::runtime_error("source ended before its declared length");
    }
    remaining -= static_cast<int64_t>(got);
    source_hash.update(plain_chunk.data(), got);
    enc_chunk.clear();
    enc.update(plain_chunk.data(), got, enc_chunk);
    dest.write_all(enc_chunk.data(), enc_chunk.size());
    object_hash.update(enc_chunk.data(), enc_chunk.size());
  }
  uint8_t extra = 0;
  if (read_src(&extra, 1) > 0) {
    throw std::runtime_error("source exceeds its declared length");
  }
  std::vector<uint8_t> tail;
  enc.finalize(tail);
  dest.write_all(tail.data(), tail.size());
  object_hash.update(tail.data(), tail.size());

  auto src_d = source_hash.finalize();
  auto obj_d = object_hash.finalize();
  return StreamEncryptResult{
    b64url_encode(src_d.data(), src_d.size()),
    b64url_encode(obj_d.data(), obj_d.size()),
    static_cast<int64_t>(prefix.size()) + plaintext_length + static_cast<int64_t>(tail.size()),
  };
}

StorageApiClient::StorageApiClient(std::string base_url, VamosKeys &keys)
    : base_url_(std::move(base_url)), keys_(keys), owner_(keys.identity()) {
  while (!base_url_.empty() && base_url_.back() == '/') {
    base_url_.pop_back();
  }
}

HttpResponse StorageApiClient::request_raw(const std::string &method, const std::string &path, const JsonVal *body) {
  std::string encoded = body ? body->dump() : "";
  std::string url = base_url_ + path;
  std::vector<std::pair<std::string, std::string>> headers;
  headers.emplace_back("Authorization", keys_.authorization(method, url, encoded));
  if (!encoded.empty()) {
    headers.emplace_back("Content-Type", "application/json");
  }
  HttpResponse resp = http_.request(method, url, headers, encoded, 30);
  if (resp.status < 200 || resp.status >= 300) {
    throw StorageError(resp.status, resp.body);
  }
  return resp;
}

JsonVal StorageApiClient::request_json(const std::string &method, const std::string &path, const JsonVal *body) {
  HttpResponse resp = request_raw(method, path, body);
  return JsonVal::parse(resp.body);
}

void StorageApiClient::put_access(const JsonVal &document) {
  request_raw("PUT", "/v1/" + owner_ + "/access", &document);
}

JsonVal StorageApiClient::get_access() {
  return request_json("GET", "/v1/" + owner_ + "/access", nullptr);
}

JsonVal StorageApiClient::register_upload(const std::string &path, const std::string &content_type,
                                          int64_t content_length, int64_t plaintext_length,
                                          const std::string &checksum, const std::string &source_checksum,
                                          bool encryption) {
  JsonVal body = JsonVal::object({
    {"path", path},
    {"contentType", content_type},
    {"contentLength", content_length},
    {"plaintextLength", plaintext_length},
    {"checksumSha256", checksum},
  });
  if (!source_checksum.empty()) {
    body.obj["sourceSha256"] = JsonVal(source_checksum);
  }
  if (!encryption) {
    body.obj["encryption"] = JsonVal(kNoEncryption);
  }
  return request_json("POST", "/v1/" + owner_ + "/uploads/presign", &body);
}

HttpResponse StorageApiClient::complete_upload(const std::string &path, const std::string &checksum) {
  JsonVal body = JsonVal::object({
    {"path", path},
    {"checksumSha256", checksum},
  });
  return request_raw("POST", "/v1/" + owner_ + "/uploads/complete", &body);
}

long StorageApiClient::upload(const std::string &path,
                              const std::function<size_t(char *, size_t)> &read_cb,
                              int64_t content_length,
                              const std::string &checksum,
                              const std::string &content_type,
                              int64_t plaintext_length,
                              const std::string &source_checksum,
                              bool encryption) {
  JsonVal signed_resp = register_upload(path, content_type, content_length, plaintext_length,
                                        checksum, source_checksum, encryption);
  if (const JsonVal *up = signed_resp.get("uploaded"); up && up->is_bool() && up->b) {
    return 200;
  }
  const JsonVal *url_val = signed_resp.get("url");
  if (!url_val || !url_val->is_string()) {
    throw std::runtime_error("Storage server returned an invalid upload URL");
  }
  const std::string &upload_url = url_val->s;
  UrlParts base_parts;
  UrlParts upload_parts;
  if (!parse_url(base_url_, base_parts) || !parse_url(upload_url, upload_parts) || upload_parts.host.empty()) {
    throw std::runtime_error("Storage server returned an invalid upload URL");
  }
  if (upload_parts.scheme != "http" && upload_parts.scheme != "https") {
    throw std::runtime_error("Storage server returned an invalid upload URL");
  }
  if (base_parts.scheme == "https" && upload_parts.scheme != "https") {
    throw std::runtime_error("Storage server returned an invalid upload URL");
  }

  std::vector<std::pair<std::string, std::string>> headers;
  if (const JsonVal *hdrs = signed_resp.get("headers"); hdrs && hdrs->is_object()) {
    for (const auto &kv : hdrs->obj) {
      if (kv.second.is_string()) {
        headers.emplace_back(kv.first, kv.second.s);
      }
    }
  }

  ProgressTracker tracker(path, content_length);
  int64_t sent_so_far = 0;
  auto wrapped_read = [&](char *dst, size_t max_len) -> size_t {
    size_t n = read_cb(dst, max_len);
    if (n != SIZE_MAX && n > 0) {
      sent_so_far += static_cast<int64_t>(n);
      tracker.update(sent_so_far);
    }
    return n;
  };

  HttpResponse put_resp = http_.put_stream(upload_url, headers, content_length, wrapped_read, 120);
  if (put_resp.status < 200 || put_resp.status >= 300) {
    throw StorageError(put_resp.status, put_resp.body);
  }
  complete_upload(path, checksum);
  tracker.complete();
  return 200;
}

}  // namespace storage
