#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "system/loggerd/storage_uploader/json_val.h"

namespace storage {

class AgentError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct AuthorizedApp {
  std::string public_key;
  std::string storage_public_key;
  bool has_storage_public_key = false;
  std::string label;
  bool has_created_at = false;
  int64_t created_at = 0;
  bool has_expires_at = false;
  int64_t expires_at = 0;
  bool perm_storage = false;
  bool perm_read = false;
  bool perm_write = false;
};

std::string default_authorized_apps_path();
std::string default_vamosd_socket_path();

// Load paired apps from $VAMOS_DATA/authorized-apps.json with stat caching and expiry filtering.
std::map<std::string, AuthorizedApp> load_authorized_apps(const std::string &path_override = "");

struct DevicePublicKeys {
  std::string identity;
  std::string signing_key;
  std::string storage_key;
};

class VamosKeys {
public:
  explicit VamosKeys(std::string socket_path = "");
  ~VamosKeys();
  VamosKeys(const VamosKeys &) = delete;
  VamosKeys &operator=(const VamosKeys &) = delete;

  DevicePublicKeys public_keys();
  std::string identity();
  std::string signing_key();
  std::string storage_key();

  JsonVal request(const std::string &method, const JsonVal &params);
  std::string authorization(const std::string &method, const std::string &url, const std::string &body = "");
  std::string sign_storage(const std::string &purpose, const JsonVal &document);
  std::vector<uint8_t> unwrap_recording_key(const std::string &key_id, const JsonVal &grant);

private:
  void connect_locked();
  void close_locked();
  JsonVal exchange_locked(const JsonVal &message, const std::string &reply_type, bool has_id, int64_t reply_id);
  std::string read_line_locked();

  std::string socket_path_;
  std::mutex mu_;
  int fd_ = -1;
  std::string read_buf_;
  int64_t next_id_ = 1;
  bool has_device_ = false;
  DevicePublicKeys device_;
};

}  // namespace storage
