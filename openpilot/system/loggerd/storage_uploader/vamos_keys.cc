#include "system/loggerd/storage_uploader/vamos_keys.h"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <tuple>
#include <unistd.h>

#include "system/loggerd/storage_uploader/crypto.h"
#include "system/loggerd/storage_uploader/http_client.h"

namespace storage {

namespace {

constexpr int kVamosProtocol = 1;
constexpr double kDefaultConnectTimeoutS = 30.0;
constexpr int kRequestTimeoutS = 10;

double wall_seconds_now() {
  using namespace std::chrono;
  return duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
}

double mono_seconds_now() {
  using namespace std::chrono;
  return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

double connect_timeout_s() {
  if (const char *env = std::getenv("VAMOSD_CONNECT_TIMEOUT_S")) {
    char *endp = nullptr;
    double val = std::strtod(env, &endp);
    if (endp && *endp == '\0' && val > 0.0) return val;
  }
  return kDefaultConnectTimeoutS;
}

void parse_permissions(const JsonVal &app, AuthorizedApp &rec) {
  const JsonVal *raw = app.get("permissions");
  if (raw && raw->is_object()) {
    bool valid = true;
    for (const auto &kv : raw->obj) {
      if ((kv.first != "storage" && kv.first != "read" && kv.first != "write") || !kv.second.is_bool()) {
        valid = false;
        break;
      }
    }
    if (valid) {
      const JsonVal *pw = raw->get("write");
      const JsonVal *pr = raw->get("read");
      const JsonVal *ps = raw->get("storage");
      bool write_p = pw && pw->b;
      bool read_p = (pr && pr->b) || write_p;
      bool storage_p = ps && ps->b;
      if (storage_p || read_p || write_p) {
        rec.perm_storage = storage_p;
        rec.perm_read = read_p;
        rec.perm_write = write_p;
        return;
      }
    }
  }
  const JsonVal *legacy = app.get("role");
  std::string role = (legacy && legacy->is_string()) ? legacy->s : "write";
  if (role == "read") {
    rec.perm_storage = true;
    rec.perm_read = true;
    rec.perm_write = false;
  } else if (role == "storage") {
    rec.perm_storage = true;
    rec.perm_read = false;
    rec.perm_write = false;
  } else {
    rec.perm_storage = true;
    rec.perm_read = true;
    rec.perm_write = true;
  }
}

struct AppsCache {
  std::mutex mu;
  bool valid = false;
  std::string path;
  std::tuple<ino_t, time_t, long, off_t> version{};
  std::map<std::string, AuthorizedApp> apps;
};

AppsCache &apps_cache() {
  static AppsCache cache;
  return cache;
}

std::map<std::string, AuthorizedApp> filter_expired(const std::map<std::string, AuthorizedApp> &apps, double now_s) {
  std::map<std::string, AuthorizedApp> out;
  for (const auto &kv : apps) {
    if (kv.second.has_expires_at && now_s >= static_cast<double>(kv.second.expires_at)) {
      continue;
    }
    out.emplace(kv.first, kv.second);
  }
  return out;
}

}  // namespace

std::string default_authorized_apps_path() {
  const char *env = std::getenv("VAMOS_DATA");
  std::string base = (env && *env) ? std::string(env) : std::string("/data/vamos");
  return base + "/authorized-apps.json";
}

std::string default_vamosd_socket_path() {
  const char *env = std::getenv("VAMOSD_SOCKET");
  return (env && *env) ? std::string(env) : std::string("/run/vamos/vamosd/vamosd.sock");
}

std::map<std::string, AuthorizedApp> load_authorized_apps(const std::string &path_override) {
  std::string path = path_override.empty() ? default_authorized_apps_path() : path_override;
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) {
    return {};
  }
  auto version = std::make_tuple(st.st_ino, st.st_ctim.tv_sec, st.st_ctim.tv_nsec, st.st_size);
  double now_s = wall_seconds_now();

  auto &cache = apps_cache();
  {
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.valid && cache.path == path && cache.version == version) {
      return filter_expired(cache.apps, now_s);
    }
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  JsonVal parsed;
  try {
    parsed = JsonVal::parse(ss.str());
  } catch (const std::exception &) {
    return {};
  }

  std::map<std::string, AuthorizedApp> apps;
  if (parsed.is_object()) {
    for (const auto &kv : parsed.obj) {
      const std::string &public_key = kv.first;
      const JsonVal &app = kv.second;
      if (!is_identity(public_key) || !app.is_object()) continue;

      AuthorizedApp rec;
      rec.public_key = public_key;
      if (const JsonVal *sk = app.get("storagePublicKey"); sk && sk->is_string()) {
        if (!xwing_public_key_valid(sk->s)) continue;
        rec.storage_public_key = sk->s;
        rec.has_storage_public_key = true;
      }
      if (const JsonVal *lbl = app.get("label"); lbl && lbl->is_string()) {
        rec.label = lbl->s;
      }
      if (const JsonVal *ca = app.get("createdAt"); ca && ca->is_number()) {
        rec.has_created_at = true;
        rec.created_at = ca->as_int();
      }
      if (const JsonVal *ea = app.get("expiresAt"); ea && ea->is_number()) {
        int64_t val = ea->as_int();
        if (val > 0) {
          rec.has_expires_at = true;
          rec.expires_at = val;
        }
      }
      parse_permissions(app, rec);
      apps.emplace(public_key, std::move(rec));
    }
  }

  {
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.valid = true;
    cache.path = path;
    cache.version = version;
    cache.apps = apps;
  }
  return filter_expired(apps, now_s);
}

VamosKeys::VamosKeys(std::string socket_path)
    : socket_path_(socket_path.empty() ? default_vamosd_socket_path() : std::move(socket_path)) {}

VamosKeys::~VamosKeys() {
  std::lock_guard<std::mutex> lk(mu_);
  close_locked();
}

void VamosKeys::close_locked() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  read_buf_.clear();
}

void VamosKeys::connect_locked() {
  double deadline = mono_seconds_now() + connect_timeout_s();
  while (true) {
    int sock = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (sock < 0) {
      throw AgentError("Failed to create Unix socket");
    }
    struct timeval tv{};
    tv.tv_sec = kRequestTimeoutS;
    tv.tv_usec = 0;
    ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path_.size() >= sizeof(addr.sun_path)) {
      ::close(sock);
      throw AgentError("The VamOS agent socket path is too long");
    }
    std::memcpy(addr.sun_path, socket_path_.c_str(), socket_path_.size() + 1);
    if (::connect(sock, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0) {
      fd_ = sock;
      read_buf_.clear();
      break;
    }
    ::close(sock);
    if (mono_seconds_now() >= deadline) {
      throw AgentError("The VamOS agent is not running");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }

  JsonVal hello = JsonVal::object({
    {"type", "hello"},
    {"protocol", kVamosProtocol},
    {"name", "openpilot"},
    {"methods", JsonVal::array()},
  });
  JsonVal reply = exchange_locked(hello, "hello", false, 0);
  const JsonVal *dev = reply.get("device");
  if (!dev || !dev->is_object()) {
    throw AgentError("The device identity is unavailable");
  }
  const JsonVal *id = dev->get("identity");
  const JsonVal *sk = dev->get("signingKey");
  const JsonVal *stk = dev->get("storageKey");
  if (!id || !id->is_string() || !sk || !sk->is_string() || !stk || !stk->is_string()) {
    throw AgentError("The device identity is unavailable");
  }
  device_.identity = id->s;
  device_.signing_key = sk->s;
  device_.storage_key = stk->s;
  has_device_ = true;
}

std::string VamosKeys::read_line_locked() {
  while (true) {
    size_t nl = read_buf_.find('\n');
    if (nl != std::string::npos) {
      std::string line = read_buf_.substr(0, nl);
      read_buf_.erase(0, nl + 1);
      return line;
    }
    char tmp[4096];
    ssize_t n = ::recv(fd_, tmp, sizeof(tmp), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw AgentError(std::string("The VamOS agent read failed: ") + std::strerror(errno));
    }
    if (n == 0) {
      throw AgentError("The VamOS agent closed the connection");
    }
    read_buf_.append(tmp, static_cast<size_t>(n));
  }
}

JsonVal VamosKeys::exchange_locked(const JsonVal &message, const std::string &reply_type, bool has_id, int64_t reply_id) {
  std::string line = message.dump();
  line.push_back('\n');
  size_t off = 0;
  while (off < line.size()) {
    ssize_t n = ::send(fd_, line.data() + off, line.size() - off, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw AgentError(std::string("The VamOS agent write failed: ") + std::strerror(errno));
    }
    if (n == 0) {
      throw AgentError("The VamOS agent closed the connection");
    }
    off += static_cast<size_t>(n);
  }

  while (true) {
    std::string raw = read_line_locked();
    JsonVal reply;
    try {
      reply = JsonVal::parse(raw);
    } catch (const std::exception &e) {
      throw AgentError(std::string("Invalid VamOS agent JSON: ") + e.what());
    }
    if (reply.str("type") == "error") {
      const JsonVal *err = reply.get("error");
      std::string msg = (err && err->is_object()) ? err->str("message", "Agent error") : "Agent error";
      throw AgentError(msg);
    }
    if (reply.str("type") == reply_type) {
      const JsonVal *id_val = reply.get("id");
      if (!has_id) {
        if (!id_val || id_val->is_null()) return reply;
      } else {
        if (id_val && id_val->is_int() && id_val->i == reply_id) return reply;
      }
    }
  }
}

DevicePublicKeys VamosKeys::public_keys() {
  std::lock_guard<std::mutex> lk(mu_);
  if (fd_ < 0) {
    try {
      connect_locked();
    } catch (...) {
      close_locked();
      throw;
    }
  }
  return device_;
}

std::string VamosKeys::identity() { return public_keys().identity; }
std::string VamosKeys::signing_key() { return public_keys().signing_key; }
std::string VamosKeys::storage_key() { return public_keys().storage_key; }

JsonVal VamosKeys::request(const std::string &method, const JsonVal &params) {
  JsonVal reply;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (int attempt = 0; attempt < 2; ++attempt) {
      try {
        if (fd_ < 0) connect_locked();
        int64_t req_id = next_id_++;
        JsonVal msg = JsonVal::object({
          {"type", "request"},
          {"id", req_id},
          {"method", method},
          {"params", params},
        });
        reply = exchange_locked(msg, "reply", true, req_id);
        break;
      } catch (const std::exception &) {
        close_locked();
        if (attempt > 0) throw;
      }
    }
  }
  if (const JsonVal *err = reply.get("error")) {
    std::string msg = err->is_object() ? err->str("message", "Agent error") : "Agent error";
    throw AgentError(msg);
  }
  const JsonVal *res = reply.get("result");
  if (!res) throw AgentError("Missing result in VamOS agent reply");
  return *res;
}

std::string VamosKeys::authorization(const std::string &method, const std::string &url, const std::string &body) {
  UrlParts parts;
  if (!parse_url(url, parts)) {
    throw std::runtime_error("Invalid URL for request authorization");
  }
  auto digest = sha256_bytes(body);
  JsonVal req = JsonVal::object({
    {"aud", parts.scheme + "://" + parts.netloc},
    {"method", method},
    {"path", parts.path_and_query},
    {"bodyHash", b64url_encode(digest.data(), digest.size())},
  });
  JsonVal res = request("sign", JsonVal::object({
    {"purpose", "request"},
    {"request", req},
  }));
  const JsonVal *auth = res.get("authorization");
  if (!auth || !auth->is_string()) {
    throw AgentError("Missing authorization in VamOS agent reply");
  }
  return auth->s;
}

std::string VamosKeys::sign_storage(const std::string &purpose, const JsonVal &document) {
  JsonVal res = request("sign", JsonVal::object({
    {"purpose", purpose},
    {"document", document},
  }));
  const JsonVal *sig = res.get("signature");
  if (!sig || !sig->is_string()) {
    throw AgentError("Missing signature in VamOS agent reply");
  }
  return sig->s;
}

std::vector<uint8_t> VamosKeys::unwrap_recording_key(const std::string &key_id, const JsonVal &grant) {
  JsonVal res = request("unwrapRecordingKey", JsonVal::object({
    {"keyId", key_id},
    {"grant", grant},
  }));
  const JsonVal *k = res.get("key");
  if (!k || !k->is_string()) {
    throw AgentError("Missing key in VamOS agent reply");
  }
  return b64url_decode(k->s);
}

}  // namespace storage
