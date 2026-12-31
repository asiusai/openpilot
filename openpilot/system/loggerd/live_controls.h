#pragma once

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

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
  uint64_t bitrate_poll_ns = 0;
  uint64_t keyframe_poll_ns = 0;
  int bitrate = 0;
  uint64_t keyframe_gen = 0;

  LiveControlState poll() {
    std::scoped_lock lk(lock);
    const uint64_t now = nanos_since_boot();
    constexpr uint64_t kKeyframePollNs = 20ULL * 1000 * 1000;  // 20 ms
    constexpr uint64_t kBitratePollNs = 100ULL * 1000 * 1000;  // 100 ms

    if (bitrate_poll_ns == 0 || now - bitrate_poll_ns >= kBitratePollNs) {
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

    if (keyframe_poll_ns == 0 || now - keyframe_poll_ns >= kKeyframePollNs) {
      keyframe_poll_ns = now;
      if (params.getBool("LivestreamRequestKeyframe")) {
        params.putBool("LivestreamRequestKeyframe", false);
        ++keyframe_gen;
      }
    }

    return {bitrate, keyframe_gen};
  }
};
