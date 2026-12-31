#pragma once

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <sys/stat.h>

#include "common/params.h"
#include "common/swaglog.h"
#include "common/timing.h"

struct LiveControlState {
  int bitrate = 0;
  uint64_t keyframe_gen = 0;
};

struct LiveControlPoller {
  std::mutex lock;
  Params params;
  std::string params_dir = params.getParamPath();
  uint64_t bitrate_poll_ns = 0;
  uint64_t keyframe_poll_ns = 0;
  int64_t last_dir_mtime_ns = -1;
  bool initialized = false;
  int bitrate = 0;
  uint64_t keyframe_gen = 0;

  LiveControlState poll() {
    std::scoped_lock lk(lock);
    const uint64_t now = nanos_since_boot();
    constexpr uint64_t kKeyframePollNs = 20ULL * 1000 * 1000;  // 20 ms
    constexpr uint64_t kBitratePollNs = 100ULL * 1000 * 1000;  // 100 ms

    const bool due_keyframe = keyframe_poll_ns == 0 || now - keyframe_poll_ns >= kKeyframePollNs;
    const bool due_bitrate = bitrate_poll_ns == 0 || now - bitrate_poll_ns >= kBitratePollNs;
    if (!due_keyframe && !due_bitrate) {
      return {bitrate, keyframe_gen};
    }

    struct stat st = {};
    int64_t dir_mtime_ns = -1;
    if (stat(params_dir.c_str(), &st) == 0) {
      dir_mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL + st.st_mtim.tv_nsec;
    }
    if (initialized && dir_mtime_ns >= 0 && dir_mtime_ns == last_dir_mtime_ns) {
      if (due_keyframe) keyframe_poll_ns = now;
      if (due_bitrate) bitrate_poll_ns = now;
      return {bitrate, keyframe_gen};
    }

    const bool dir_changed = !initialized || dir_mtime_ns < 0 || dir_mtime_ns != last_dir_mtime_ns;
    bool cleared_keyframe = false;

    if (dir_changed || due_bitrate) {
      bitrate_poll_ns = now;
      std::string val = params.get("LivestreamEncoderBitrate");
      if (!val.empty()) {
        char *end = nullptr;
        errno = 0;
        long parsed = std::strtol(val.c_str(), &end, 10);
        if (errno == 0 && end != val.c_str() && *end == '\0' && parsed > 0 && parsed <= INT_MAX) {
          bitrate = static_cast<int>(parsed);
        } else {
          LOGE("invalid LivestreamEncoderBitrate value '%s'", val.c_str());
        }
      }
    }

    if (dir_changed || due_keyframe) {
      keyframe_poll_ns = now;
      if (params.getBool("LivestreamRequestKeyframe")) {
        params.putBool("LivestreamRequestKeyframe", false);
        ++keyframe_gen;
        cleared_keyframe = true;
      }
    }

    initialized = true;
    // If we just wrote LivestreamRequestKeyframe, force one follow-up check so a concurrent
    // write within the same coarse filesystem mtime tick is never missed.
    last_dir_mtime_ns = cleared_keyframe ? -1 : dir_mtime_ns;
    return {bitrate, keyframe_gen};
  }
};
