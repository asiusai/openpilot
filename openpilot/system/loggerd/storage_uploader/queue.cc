#include "system/loggerd/storage_uploader/queue.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <system_error>
#include <time.h>
#include <unistd.h>
#include <zstd.h>

namespace storage {

namespace {

bool is_enodata(int err) {
#ifdef ENOATTR
  if (err == ENOATTR) return true;
#endif
  return err == ENODATA;
}

bool ensure_parent_dirs(const std::string &dir_path, mode_t mode) {
  if (dir_path.empty() || dir_path == "/") return true;
  struct stat st{};
  if (::stat(dir_path.c_str(), &st) == 0) {
    return S_ISDIR(st.st_mode);
  }
  size_t slash = dir_path.rfind('/');
  if (slash != std::string::npos && slash > 0) {
    if (!ensure_parent_dirs(dir_path.substr(0, slash), mode)) return false;
  }
  if (::mkdir(dir_path.c_str(), mode) == 0 || errno == EEXIST) {
    return true;
  }
  return false;
}

std::string parent_dir(const std::string &path) {
  size_t slash = path.rfind('/');
  if (slash == std::string::npos) return ".";
  if (slash == 0) return "/";
  return path.substr(0, slash);
}

std::string basename_str(const std::string &path) {
  size_t slash = path.rfind('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

int64_t stat_mtime_ns(const struct stat &st) {
  return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
}

}  // namespace

bool is_auto_upload_file(const std::string &name) {
  return name == "qlog" || name == "qlog.zst" || name == "qcamera.mp4";
}

bool is_route_file(const std::string &name) {
  return is_auto_upload_file(name) || name == "rlog" || name == "rlog.zst" ||
         name == "fcamera.mp4" || name == "ecamera.mp4" || name == "dcamera.mp4";
}

bool is_cenc_file(const std::string &name) {
  return name == "qcamera.mp4" || name == "fcamera.mp4" || name == "ecamera.mp4" || name == "dcamera.mp4";
}

bool is_route_segment_name(const std::string &name) {
  size_t pos = name.rfind("--");
  if (pos == std::string::npos || pos == 0 || pos + 2 >= name.size()) return false;
  for (size_t i = 0; i < pos; ++i) {
    unsigned char c = static_cast<unsigned char>(name[i]);
    if (!(std::isalnum(c) || c == '_' || c == '-')) return false;
  }
  for (size_t i = pos + 2; i < name.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
  }
  return true;
}

std::string route_id_from_segment(const std::string &segment_folder) {
  size_t pos = segment_folder.rfind("--");
  if (pos == std::string::npos) {
    throw std::runtime_error("Invalid segment folder: " + segment_folder);
  }
  return segment_folder.substr(0, pos);
}

std::string object_path(const std::string &key) {
  size_t slash = key.find('/');
  if (slash == std::string::npos) {
    throw std::runtime_error("Invalid recording key: " + key);
  }
  std::string folder = key.substr(0, slash);
  std::string name = key.substr(slash + 1);
  size_t sep = folder.rfind("--");
  if (sep == std::string::npos) {
    throw std::runtime_error("Invalid segment key: " + key);
  }
  std::string route = folder.substr(0, sep);
  std::string seg = folder.substr(sep + 2);
  return "recordings/" + route + "/files/" + seg + "/" + name;
}

std::string summary_path(const std::string &root, const std::string &route_id) {
  return root + "/.summaries/" + route_id + ".json";
}

std::string summary_sidecar_path(const std::string &root, const std::string &route_id, const std::string &suffix) {
  return root + "/.summaries/" + route_id + suffix;
}

std::string summary_storage_path(const std::string &route_id) {
  return "recordings/" + route_id + "/summary.json";
}

double monotonic_seconds() {
  struct timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

int64_t wall_time_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string shm_dir_path() {
#ifdef __APPLE__
  return "/tmp";
#else
  return "/dev/shm";
#endif
}

std::string progress_status_path() {
  if (const char *env = std::getenv("ASIUS_UPLOAD_PROGRESS_PATH"); env && *env) {
    return env;
  }
  return shm_dir_path() + "/asius-" + std::to_string(::getuid()) + "/upload-progress.json";
}

std::string request_stamp_path() {
  if (const char *env = std::getenv("ASIUS_UPLOAD_REQUEST_STAMP_PATH"); env && *env) {
    return env;
  }
  return shm_dir_path() + "/asius-" + std::to_string(::getuid()) + "/upload-requests.stamp";
}

bool atomic_write_file(const std::string &path, const std::string &content, mode_t mode, bool fsync_file) {
  std::string dir = parent_dir(path);
  std::string own_shm_name = "asius-" + std::to_string(::getuid());
  mode_t dir_mode = (basename_str(dir) == own_shm_name) ? 0700 : 0755;
  if (!ensure_parent_dirs(dir, dir_mode)) return false;
  if (dir_mode == 0700) {
    ::chmod(dir.c_str(), 0700);
  }

  std::string tmpl = dir + "/." + basename_str(path) + ".tmp.XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  int fd = ::mkstemp(buf.data());
  if (fd < 0) return false;
  std::string tmp_path(buf.data());

  bool ok = true;
  size_t off = 0;
  while (off < content.size()) {
    ssize_t n = ::write(fd, content.data() + off, content.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    off += static_cast<size_t>(n);
  }
  if (ok && fsync_file) {
    if (::fsync(fd) != 0) ok = false;
  }
  if (ok) {
    ::fchmod(fd, mode);
  }
  ::close(fd);

  if (!ok || ::rename(tmp_path.c_str(), path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    return false;
  }
  return true;
}

void save_json_atomic(const std::string &path, const JsonVal &val) {
  if (!atomic_write_file(path, val.dump(), 0644, true)) {
    throw std::runtime_error("Failed to save JSON to " + path);
  }
}

void touch_file(const std::string &path) {
  ensure_parent_dirs(parent_dir(path), 0755);
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT, 0644);
  if (fd >= 0) ::close(fd);
}

bool attribute_set(const std::string &path, const std::string &attr_name) {
  char buf[16];
  ssize_t n = ::lgetxattr(path.c_str(), attr_name.c_str(), buf, sizeof(buf));
  if (n < 0) {
    if (is_enodata(errno)) return false;
    throw std::system_error(errno, std::generic_category(), "lgetxattr(" + path + ")");
  }
  return n == 1 && buf[0] == '1';
}

bool attribute_set_nothrow(const std::string &path, const std::string &attr_name, bool *out_err) {
  char buf[16];
  ssize_t n = ::lgetxattr(path.c_str(), attr_name.c_str(), buf, sizeof(buf));
  if (n < 0) {
    if (is_enodata(errno)) {
      if (out_err) *out_err = false;
      return false;
    }
    if (out_err) *out_err = true;
    return false;
  }
  if (out_err) *out_err = false;
  return n == 1 && buf[0] == '1';
}

bool set_uploaded_attr(const std::string &path) {
  return ::lsetxattr(path.c_str(), kUploadAttrName, kAttrValue, 1, 0) == 0;
}

UploadFailure read_upload_failure(const std::string &path) {
  UploadFailure out;
  ssize_t sz = ::lgetxattr(path.c_str(), kErrorAttrName, nullptr, 0);
  if (sz <= 0 || sz > 4096) return out;
  std::string raw(static_cast<size_t>(sz), '\0');
  ssize_t got = ::lgetxattr(path.c_str(), kErrorAttrName, &raw[0], raw.size());
  if (got != sz) return out;
  struct stat st{};
  if (::lstat(path.c_str(), &st) != 0) return out;
  try {
    JsonVal parsed = JsonVal::parse(raw);
    if (!parsed.is_object()) return out;
    const JsonVal *fsize = parsed.get("size");
    const JsonVal *fmtime = parsed.get("mtimeNs");
    if (!fsize || !fmtime || !fsize->is_int() || !fmtime->is_int()) return out;
    if (fsize->i != static_cast<int64_t>(st.st_size) || fmtime->i != stat_mtime_ns(st)) return out;
    out.valid = true;
    const JsonVal *perm = parsed.get("permanent");
    out.permanent = perm && perm->is_bool() && perm->b;
    out.reason = parsed.str("reason");
  } catch (const std::exception &) {
    return UploadFailure{};
  }
  return out;
}

void clear_upload_failure(const std::string &path) {
  if (::lremovexattr(path.c_str(), kErrorAttrName) != 0) {
    if (!is_enodata(errno) && errno != ENOENT) {
      throw std::system_error(errno, std::generic_category(), "lremovexattr(" + path + ")");
    }
  }
}

void record_upload_failure(const std::string &path, bool invalid_recording) {
  struct stat st{};
  if (::lstat(path.c_str(), &st) != 0) return;
  std::string reason = invalid_recording ? "Recording is incomplete or invalid" : "Upload failed; retry scheduled";
  JsonVal failure = JsonVal::object({
    {"size", static_cast<int64_t>(st.st_size)},
    {"mtimeNs", stat_mtime_ns(st)},
    {"permanent", invalid_recording},
    {"reason", reason},
  });
  std::string encoded = failure.dump();
  ::lsetxattr(path.c_str(), kErrorAttrName, encoded.data(), encoded.size(), 0);
}

void write_progress(const JsonVal &value) {
  JsonVal copy = value;
  if (copy.is_object()) {
    copy.obj["updated"] = JsonVal(monotonic_seconds());
  }
  atomic_write_file(progress_status_path(), copy.dump(), 0600, false);
}

void publish_error(const std::string &path, const std::string &error) {
  write_progress(JsonVal::object({
    {"path", path},
    {"sent", int64_t(0)},
    {"total", int64_t(0)},
    {"error", error},
  }));
}

ProgressTracker::ProgressTracker(std::string path, int64_t total)
    : path_(std::move(path)), total_(total), last_(-1.0) {
  publish(0, true);
}

void ProgressTracker::publish(int64_t sent, bool force) {
  double now = monotonic_seconds();
  if (!force && now - last_ < 0.25) return;
  last_ = now;
  write_progress(JsonVal::object({
    {"path", path_},
    {"sent", sent},
    {"total", total_},
  }));
}

void ProgressTracker::update(int64_t sent) {
  int64_t cap = std::max<int64_t>(0, total_ - 1);
  publish(std::min(sent, cap), false);
}

void ProgressTracker::complete() {
  publish(total_, true);
}

std::vector<uint8_t> zstd_compress_file(const std::string &filepath, int level) {
  int fd = ::open(filepath.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open " + filepath + ": " + std::strerror(errno));
  }
  ZSTD_CCtx *cctx = ZSTD_createCCtx();
  if (!cctx) {
    ::close(fd);
    throw std::runtime_error("ZSTD_createCCtx failed");
  }
  ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);

  std::vector<uint8_t> in_buf(ZSTD_CStreamInSize());
  std::vector<uint8_t> out_chunk(ZSTD_CStreamOutSize());
  std::vector<uint8_t> result;

  try {
    bool finished = false;
    while (!finished) {
      ssize_t n = ::read(fd, in_buf.data(), in_buf.size());
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("Read failed on " + filepath);
      }
      bool last_chunk = (n == 0);
      ZSTD_EndDirective mode = last_chunk ? ZSTD_e_end : ZSTD_e_continue;
      ZSTD_inBuffer input{in_buf.data(), static_cast<size_t>(n), 0};
      bool done = false;
      while (!done) {
        ZSTD_outBuffer output{out_chunk.data(), out_chunk.size(), 0};
        size_t remaining = ZSTD_compressStream2(cctx, &output, &input, mode);
        if (ZSTD_isError(remaining)) {
          throw std::runtime_error(std::string("ZSTD compression failed: ") + ZSTD_getErrorName(remaining));
        }
        if (output.pos > 0) {
          result.insert(result.end(), out_chunk.data(), out_chunk.data() + output.pos);
        }
        done = last_chunk ? (remaining == 0) : (input.pos == input.size);
      }
      finished = last_chunk;
    }
  } catch (...) {
    ZSTD_freeCCtx(cctx);
    ::close(fd);
    throw;
  }

  ZSTD_freeCCtx(cctx);
  ::close(fd);
  return result;
}

}  // namespace storage
