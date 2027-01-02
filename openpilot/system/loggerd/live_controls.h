#pragma once

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>

#include "msgq/visionipc/visionipc_client.h"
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

// Drop-in replacements for the upstream encoderd helpers. Upstream reads both params from disk for every
// frame and encoder. These share one rate-limited poller and apply a value only when it changed for that encoder.
inline LiveControlPoller &live_control_poller() {
  static LiveControlPoller poller;
  return poller;
}

// Value last applied to each encoder. Each encoder lives on one encoder thread for the life of that thread.
inline LiveControlState &live_control_applied(const void *encoder) {
  thread_local std::unordered_map<const void *, LiveControlState> applied;
  return applied[encoder];
}

template <typename E>
void encoder_set_bitrate(std::unique_ptr<E> &e) {
  const int bitrate = live_control_poller().poll().bitrate;
  int &applied = live_control_applied(e.get()).bitrate;
  if (bitrate <= 0 || bitrate == applied) return;
  e->set_bitrate(bitrate);
  applied = bitrate;
}

template <typename E>
void encoder_request_keyframe(std::unique_ptr<E> &e) {
  const uint64_t keyframe_gen = live_control_poller().poll().keyframe_gen;
  uint64_t &applied = live_control_applied(e.get()).keyframe_gen;
  if (keyframe_gen == applied) return;
  e->request_keyframe();
  applied = keyframe_gen;
}

// Asius: return true when the encoder thread must reconnect. This happens when the client is disconnected or
// no frame arrived for 2 s (for example after a camerad restart). Always false on other hardware.
inline bool encoder_frame_timeout(VisionIpcClient &client, const VisionBuf *buf, const char *name) {
#ifdef __ASIUS_HARDWARE__
  constexpr uint64_t reconnect_timeout_ns = 2ULL * 1000 * 1000 * 1000;
  thread_local uint64_t last_frame_ns = 0;
  const uint64_t now = nanos_since_boot();
  if (buf != nullptr || last_frame_ns == 0) {
    last_frame_ns = now;
    return false;
  }
  if (!client.is_connected() || now - last_frame_ns >= reconnect_timeout_ns) {
    LOGW("encoder %s reconnecting after camera frame timeout", name);
    last_frame_ns = now;  // give the new connection a full timeout
    return true;
  }
#else
  (void)client, (void)buf, (void)name;
#endif
  return false;
}
