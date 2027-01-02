#pragma once

#include <cstdint>
#include <string>
#include <sys/types.h>
#include <vector>

#include "system/loggerd/storage_uploader/json_val.h"

namespace storage {

inline constexpr const char *kUploadAttrName = "user.upload";
inline constexpr const char *kRequestAttrName = "user.asius_upload_requested";
inline constexpr const char *kErrorAttrName = "user.asius_upload_error";
inline constexpr const char *kAttrValue = "1";
inline constexpr int64_t kMaxFileBytes = 128LL * 1024 * 1024;
inline constexpr int kLogCompressionLevel = 10;

bool is_auto_upload_file(const std::string &name);
bool is_route_file(const std::string &name);
bool is_cenc_file(const std::string &name);
bool is_route_segment_name(const std::string &name);

std::string route_id_from_segment(const std::string &segment_folder);
std::string object_path(const std::string &key);
std::string summary_path(const std::string &root, const std::string &route_id);
std::string summary_sidecar_path(const std::string &root, const std::string &route_id, const std::string &suffix);
std::string summary_storage_path(const std::string &route_id);

double monotonic_seconds();
int64_t wall_time_ms();

std::string shm_dir_path();
std::string progress_status_path();
std::string request_stamp_path();

bool atomic_write_file(const std::string &path, const std::string &content, mode_t mode, bool fsync_file);
void save_json_atomic(const std::string &path, const JsonVal &val);
void touch_file(const std::string &path);

// Xattr helpers (never follow symlinks).
bool attribute_set(const std::string &path, const std::string &attr_name);
bool attribute_set_nothrow(const std::string &path, const std::string &attr_name, bool *out_err = nullptr);
bool set_uploaded_attr(const std::string &path);

struct UploadFailure {
  bool valid = false;
  bool permanent = false;
  std::string reason;
};

UploadFailure read_upload_failure(const std::string &path);
void clear_upload_failure(const std::string &path);
void record_upload_failure(const std::string &path, bool invalid_recording);

void write_progress(const JsonVal &value);
void publish_error(const std::string &path, const std::string &error);

class ProgressTracker {
public:
  ProgressTracker(std::string path, int64_t total);
  void publish(int64_t sent, bool force = false);
  void update(int64_t sent);
  void complete();

private:
  std::string path_;
  int64_t total_ = 0;
  double last_ = -1.0;
};

// Compress a file with zstd (matching openpilot.common.utils.get_upload_stream).
std::vector<uint8_t> zstd_compress_file(const std::string &filepath, int level = kLogCompressionLevel);

}  // namespace storage
