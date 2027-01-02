// Direct mainline Linux V4L2 / Media Controller camera pipeline for Asius v0
// (Dragon Q6A: 3x OS04C10 + Qualcomm CAMSS VFE175 PIX zero-copy NV12).
// Uses standard V4L2 subdev formats, VIDIOC_S_EXT_CTRLS sensor controls,
// kernel ISP defaults (including narrow-road vignetting on vfe0), and zero-copy
// DMABUF capture directly into VisionIPC buffers.

#include "system/camerad/cameras/camera_common.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <linux/media.h>
#include <linux/media-bus-format.h>
#include <linux/qcom-camss-vfe.h>
#include <linux/v4l2-subdev.h>
#include <linux/videodev2.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/swaglog.h"
#include "common/timing.h"
#include "common/util.h"
#include "msgq/visionipc/visionipc_server.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "openpilot/cereal/visionstream.h"
#include "system/camerad/cameras/nv12_info.h"

namespace {

constexpr uint32_t FRAME_WIDTH = 2688, FRAME_HEIGHT = 1520, OUT_SCALE = 2;
constexpr uint32_t OUT_WIDTH = FRAME_WIDTH / OUT_SCALE, OUT_HEIGHT = FRAME_HEIGHT / OUT_SCALE;
constexpr float PIXEL_SIZE_MM = 0.002f;
constexpr uint16_t ONE_PIX_CSID_SOURCE_PAD = 4;
constexpr int kVfeQueueDepth = 4;
constexpr uint64_t CAMERA_RECONNECT_TIMEOUT_NS = 30000000000ULL;

constexpr uint32_t OS04_20FPS_VTS = 2270, OS04_DRIVER_VTS = 2360;
constexpr int EXPOSURE_TIME_MIN = 2, ANALOG_GAIN_MAX_IDX = 0x28;

// OS04C10 analog gain registers; real gain == reg / 128.0f.
constexpr int32_t ANALOG_GAINS_REG[ANALOG_GAIN_MAX_IDX + 1] = {
  0x080, 0x088, 0x090, 0x098, 0x0A0, 0x0A8, 0x0B0, 0x0B8, 0x0C0, 0x0C8, 0x0D8,
  0x0E8, 0x0F8, 0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
  0x190, 0x1B0, 0x1D0, 0x1F0, 0x200, 0x220, 0x240, 0x260, 0x280, 0x2A0, 0x2C0,
  0x2E0, 0x300, 0x320, 0x340, 0x380, 0x3C0, 0x400, 0x440,
};
inline float analog_gain(int idx) { return ANALOG_GAINS_REG[idx] * (1.0f / 128.0f); }

struct CameraRoute {
  int cam_num;
  VisionStreamType stream_type;
  const char *publish_name;
  cereal::FrameData::Builder (cereal::Event::Builder::*init_state)();
  const char *disable_env, *csiphy, *csid, *vfe, *video, *sensor;
  int i2c_bus, lanes;
  float focal_len;
  bool driver;
};

constexpr CameraRoute ROUTES[3] = {
  {0, VISION_STREAM_WIDE_ROAD, "wideRoadCameraState", &cereal::Event::Builder::initWideRoadCameraState,
   "DISABLE_WIDE_ROAD", "msm_csiphy3", "msm_csid1", "msm_vfe1_pix", "msm_vfe1_video3", "os04c10 20-0036", 20, 2, 1.71f, false},
  {1, VISION_STREAM_NARROW_ROAD, "narrowRoadCameraState", &cereal::Event::Builder::initNarrowRoadCameraState,
   "DISABLE_ROAD", "msm_csiphy2", "msm_csid0", "msm_vfe0_pix", "msm_vfe0_video3", "os04c10 18-0036", 18, 2, 8.0f, false},
  {2, VISION_STREAM_CABIN, "cabinCameraState", &cereal::Event::Builder::initCabinCameraState,
   "DISABLE_DRIVER", "msm_csiphy0", "msm_csid2", "msm_vfe2_pix", "msm_vfe2_video3", "os04c10 16-0036", 16, 4, 1.71f, true},
};

bool frame_sync_enabled() {
  static const bool enabled = getenv("CAMERAD_NO_FRAME_SYNC") == nullptr;
  return enabled;
}

int64_t monotonic_raw_ns() {
  struct timespec ts = {};
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

struct PendingCtrls {
  bool has_vts = false, has_exp = false;
  uint32_t vts = 0;
  int32_t exposure = 0, gain_reg = 0;
  int lock_tag = -1;
  bool empty() const { return !has_vts && !has_exp; }
  void clear() { has_vts = has_exp = false; lock_tag = -1; }
};

bool apply_v4l2_ctrls(int sensor_fd, const PendingCtrls &p) {
  if (sensor_fd < 0 || p.empty()) return true;
  struct v4l2_ext_control ctrls[3] = {};
  uint32_t count = 0;
  if (p.has_vts) ctrls[count++] = {.id = V4L2_CID_VBLANK, .value = static_cast<int32_t>(p.vts) - static_cast<int32_t>(FRAME_HEIGHT)};
  if (p.has_exp) {
    ctrls[count++] = {.id = V4L2_CID_EXPOSURE, .value = p.exposure};
    ctrls[count++] = {.id = V4L2_CID_ANALOGUE_GAIN, .value = p.gain_reg};
  }
  struct v4l2_ext_controls ext = {.which = V4L2_CTRL_WHICH_CUR_VAL, .count = count, .controls = ctrls};
  return HANDLE_EINTR(ioctl(sensor_fd, VIDIOC_S_EXT_CTRLS, &ext)) == 0;
}

// ---- 20 Hz CLOCK_MONOTONIC_RAW software phase lock ----

struct FrameClock {
  static constexpr int64_t PERIOD_NS = 50000000LL;
  int64_t t0 = 0;
  bool started() const { return t0 != 0; }
  int64_t phase(int64_t t_raw) const {
    int64_t e = (t_raw - t0) % PERIOD_NS;
    if (e > PERIOD_NS / 2) e -= PERIOD_NS;
    if (e <= -PERIOD_NS / 2) e += PERIOD_NS;
    return e;
  }
};

struct SyncMode { uint32_t base_vts; double line_ns, rate; };
constexpr SyncMode ROAD_SYNC_MODE = {OS04_20FPS_VTS - 4, 22025.0, 3.6};
constexpr SyncMode DRIVER_SYNC_MODE = {OS04_DRIVER_VTS - 4, 21170.0, 7.0};

class FrameClockLock {
public:
  static constexpr int64_t TRACK_ENTER_NS = 150000, LOST_NS = 1500000, ADVANCE_MAX_NS = 1500000;
  static constexpr double JUMP_GATE_NS = 200000.0;
  static constexpr int MAX_WINDOW = 40;

  const char *name = "";
  bool failed = false, locked = false;
  double rate = 3.6;
  int64_t offset_ns = 0, window_phase_ns = 0;
  int steps = 0, frames = 0;

  void init(const char *n, const SyncMode &m, int64_t off_ns) {
    name = n; base_vts = m.base_vts; max_lines = static_cast<int>(0xff - (m.base_vts & 0xff));
    line_ns = m.line_ns; rate = m.rate; offset_ns = off_ns;
  }
  void delay(int64_t ns, int skip) {
    delay_lines = static_cast<int>(std::lround(ns / line_ns));
    settle = skip; acq_n = 0; steps++;
  }
  void fail(const char *what) {
    LOGE("frame clock: %s %s write failed; lock disabled", name, what);
    failed = true;
  }

  void on_frame(bool have_phase, int64_t phase_ns, PendingCtrls &pending) {
    if (failed) return;
    frames++;
    if (have_phase) { if (tracking) track(phase_ns); else acquire(phase_ns); }
    int n = 0;
    if (advance_frames > 0) {
      advance_frames--;
    } else {
      acc += rate + corr;
      n = std::clamp(static_cast<int>(std::floor(acc)), 0, max_lines);
      acc = std::clamp(acc - n, -2.0, 2.0);
      lines_since_mid += n;
    }
    frames_since_mid++;
    if (delay_lines > 0 || long_frame) {
      pending.has_vts = true;
      pending.vts = static_cast<uint32_t>(static_cast<int>(base_vts) + n + delay_lines);
      long_frame = delay_lines > 0;
      delay_lines = 0;
      written_lines = n;
    } else if (n != written_lines) {
      pending.has_vts = true;
      pending.vts = static_cast<uint32_t>(static_cast<int>(base_vts) + n);
      written_lines = n;
    }
  }

private:
  struct Gains { int window; double phase, rate, max_lines, max_rate_step; };
  static Gains gains(int w) {
    if (w < 3) return {8, 0.6, 0.6, 40.0, 2.0};
    if (w < 13) return {20, 0.5, 0.4, 12.0, 0.15};
    return {MAX_WINDOW, 0.3, 0.2, 4.0, 0.03};
  }

  void acquire(int64_t phase_ns) {
    if (settle > 0) { settle--; return; }
    acq_min = acq_n++ == 0 ? phase_ns : std::min(acq_min, phase_ns);
    window_phase_ns = acq_min;
    if (acq_n < 2) return;
    if (std::llabs(acq_min) <= TRACK_ENTER_NS) {
      tracking = true; window_n = windows = gated = 0; have_prev = false; corr = 0.0;
      if (!locked) {
        locked = true;
        LOGW("frame clock: %s locked, phase %.3f ms after %d frames, %d steps", name, acq_min / 1e6, frames, steps);
      }
      return;
    }
    if (acq_n < 4) return;
    if (acq_min > 0 && acq_min <= ADVANCE_MAX_NS) {
      advance_frames = std::max(1, static_cast<int>(std::lround(acq_min / (rate * line_ns))));
      settle = advance_frames + 1; acq_n = 0; steps++;
      return;
    }
    delay(acq_min < 0 ? -acq_min : FrameClock::PERIOD_NS - acq_min, 1);
  }

  void track(int64_t phase_ns) {
    const Gains g = gains(windows);
    window[window_n++] = phase_ns;
    if (window_n == g.window / 2) { lines_half = lines_since_mid; frames_half = frames_since_mid; }
    if (window_n < g.window) return;
    std::nth_element(window, window + g.window / 5, window + g.window);
    const int64_t m = window[g.window / 5];
    window_phase_ns = m; window_n = 0; windows++;
    if (std::llabs(m) > LOST_NS) {
      LOGW("frame clock: %s lost the clock, phase %.3f ms; acquiring again", name, m / 1e6);
      tracking = false; acq_n = 0;
      return;
    }
    const double phase_lines = m / line_ns;
    if (have_prev && frames_half > 0) {
      const double rate_est = (lines_half - (phase_lines - prev_phase_lines)) / frames_half;
      if (windows > 3 && std::abs((rate - rate_est) * frames_half * line_ns) > JUMP_GATE_NS && gated < 2) {
        gated++; corr = 0.0; return;
      }
      rate = std::clamp(rate + std::clamp(g.rate * (rate_est - rate), -g.max_rate_step, g.max_rate_step), 0.5, 30.0);
    }
    gated = 0; have_prev = true; prev_phase_lines = phase_lines;
    lines_since_mid -= lines_half; frames_since_mid -= frames_half;
    corr = -std::clamp(g.phase * phase_lines, -g.max_lines, g.max_lines) / gains(windows).window;
  }

  uint32_t base_vts = OS04_20FPS_VTS - 4;
  int max_lines = 0, written_lines = 0, delay_lines = 0, advance_frames = 0, settle = 0;
  int acq_n = 0, window_n = 0, windows = 0, gated = 0;
  int lines_since_mid = 0, frames_since_mid = 0, lines_half = 0, frames_half = 0;
  double line_ns = 22025.0, acc = 0.0, corr = 0.0, prev_phase_lines = 0.0;
  bool tracking = false, long_frame = false, have_prev = false;
  int64_t acq_min = 0, window[MAX_WINDOW] = {};
};

class FrameSync {
public:
  static constexpr int ROAD = 0, WIDE = 1, START_SAMPLES = 2, ACQUIRE_TIMEOUT_FRAMES = 160;
  bool enabled = false, have_driver = false, timed_out = false;
  FrameClock clock;
  FrameClockLock cam[2], driver;

  void init(bool en, bool has_drv) {
    enabled = en; have_driver = has_drv;
    cam[ROAD].init("road", ROAD_SYNC_MODE, 0);
    cam[WIDE].init("wide", ROAD_SYNC_MODE, 0);
    driver.init("driver", DRIVER_SYNC_MODE, FrameClock::PERIOD_NS / 2);
  }
  bool acquiring() const {
    if (!enabled || timed_out || cam[ROAD].failed || cam[WIDE].failed) return false;
    return !(cam[ROAD].locked && cam[WIDE].locked && (!have_driver || driver.locked || driver.failed));
  }
  void on_frame(int which, int64_t sof_raw_ns, PendingCtrls &pending) {
    if (!enabled) return;
    frames++;
    const bool started = clock.started();
    if (!started) {
      const int64_t P = FrameClock::PERIOD_NS;
      sof[which] = seen[which]++ ? std::min(sof[which] + P, sof_raw_ns) : sof_raw_ns;
      if (seen[ROAD] >= START_SAMPLES && seen[WIDE] >= START_SAMPLES) {
        int64_t d = (sof[ROAD] - sof[WIDE]) % P;
        if (d > P / 2) d -= P;
        if (d <= -P / 2) d += P;
        const int later = d >= 0 ? ROAD : WIDE;
        clock.t0 = sof[later];
        cam[1 - later].delay(std::llabs(d), 1 - later == which ? 1 : 2);
        LOGW("frame clock started on the %s camera; road minus wide %.3f ms", later == ROAD ? "road" : "wide", d / 1e6);
      }
    }
    cam[which].on_frame(started, started ? clock.phase(sof_raw_ns) : 0, pending);
    if (!timed_out && acquiring() && frames >= 2 * ACQUIRE_TIMEOUT_FRAMES) {
      timed_out = true;
      LOGE("frame clock: lock timed out, road=%.3f ms, wide=%.3f ms, driver=%.3f ms; publishing unlocked",
           cam[ROAD].window_phase_ns / 1e6, cam[WIDE].window_phase_ns / 1e6, driver.window_phase_ns / 1e6);
    }
  }
  int64_t on_driver_frame(int64_t sof_raw_ns, PendingCtrls &pending) {
    if (!enabled || !have_driver) return 0;
    const bool started = clock.started();
    const int64_t phase = started ? clock.phase(sof_raw_ns - driver.offset_ns) : 0;
    driver.on_frame(started, phase, pending);
    return phase;
  }

private:
  int frames = 0, seen[2] = {};
  int64_t sof[2] = {};
};

// ---- Auto-exposure & 4-way unrolled ARM64 luminance histogram ----

Rect get_exposure_rect(int cam_num, float fl_pix, int width, int height) {
  struct Target { int top, width, height; float focal_length; };
  constexpr Target targets[] = {{400, 1734, 524, 567.0f}, {160, 1734, 986, 2648.0f}, {242, 1736, 906, 567.0f}};
  const auto &t = targets[std::clamp(cam_num, 0, 2)];
  const float scale = fl_pix / t.focal_length;
  const int half_w = static_cast<int>(scale * t.width / 2), above_c = static_cast<int>(scale * (604 - t.top));
  int x = std::max(0, width / 2 - half_w), y = std::max(0, height / 2 - above_c);
  int w = std::min(std::max(0, std::min(static_cast<int>(scale * t.width), width / 2 + half_w)), width - x);
  int h = std::min(std::max(0, std::min(static_cast<int>(scale * t.height), height / 2 + above_c)), height - y);
  return {x, y, w, h};
}

float calculate_exposure_value_fast(const uint8_t * __restrict pix_ptr, int stride, Rect ae, int y_skip) {
  if (ae.w <= 0 || ae.h <= 0 || y_skip <= 0) return 0.0f;
  uint32_t h0[256] = {}, h1[256] = {}, h2[256] = {}, h3[256] = {};
  const int y_end = ae.y + ae.h, x_end = ae.x + ae.w;
  const uint32_t lum_total = static_cast<uint32_t>((ae.h + y_skip - 1) / y_skip) * static_cast<uint32_t>((ae.w + 1) / 2);

  for (int y = ae.y; y < y_end; y += y_skip) {
    const uint8_t *row = pix_ptr + y * stride;
    int x = ae.x;
    for (; x + 7 < x_end; x += 8) {
      uint64_t w;
      memcpy(&w, row + x, sizeof(w));
      h0[w & 0xff]++; h1[(w >> 16) & 0xff]++; h2[(w >> 32) & 0xff]++; h3[(w >> 48) & 0xff]++;
    }
    for (; x < x_end; x += 2) h0[row[x]]++;
  }
  for (int i = 0; i < 256; i++) h0[i] += h1[i] + h2[i] + h3[i];

  const uint32_t half = lum_total / 2;
  for (uint32_t i = 255, cur = 0; ; i--) {
    cur += h0[i];
    if (cur >= half || i == 0) return i / 256.0f;
  }
}

struct AutoExposure {
  int cam_num = 0, exposure_time = 200, exposure_time_max = 2262, gain_idx = 0;
  float ev_scale = 150.0f, min_ev = 2.0f, max_ev = 10000.0f;
  bool dc_gain_enabled = false;
  float cur_ev[3] = {}, measured_grey_fraction = 0.0f, target_grey_fraction = 0.125f;

  void init(int cam, int exp_max, float scale) {
    cam_num = cam; exposure_time = 200; exposure_time_max = exp_max; ev_scale = scale; gain_idx = 0;
    min_ev = EXPOSURE_TIME_MIN * analog_gain(0);
    max_ev = exposure_time_max * analog_gain(ANALOG_GAIN_MAX_IDX);
    cur_ev[0] = cur_ev[1] = cur_ev[2] = analog_gain(0) * exposure_time;
  }
  float total_gain() const { return analog_gain(gain_idx); }
  float exposure_val_percent(uint32_t fid) const {
    return std::clamp((cur_ev[fid % 3] - min_ev) / (max_ev - min_ev), 0.0f, 1.0f) * 100.0f;
  }

  bool update(float grey_frac, uint32_t fid) {
    constexpr double target_mins[] = {0.1, 0.1, 0.125};
    constexpr float k_grey = 0.005f / 1.005f, k_ev = 0.5f;
    const int old_t = exposure_time, old_g = gain_idx;
    const float grey = std::max(grey_frac, 1.0f / 256.0f);
    const float cur_ev_ = cur_ev[(fid - 1) % 3] * ev_scale;
    float new_target = static_cast<float>(std::clamp(
      0.4 - 0.3 * std::log2(1.0 + 0.01 * cur_ev_) / std::log2(6000.0), target_mins[std::clamp(cam_num, 0, 2)], 0.4));
    float target_grey = (1.0f - k_grey) * target_grey_fraction + k_grey * new_target;
    float desired_ev = std::clamp(cur_ev_ / ev_scale * target_grey / grey, min_ev, max_ev);
    desired_ev = ((1.0f - k_ev) / 3.0f) * (cur_ev[0] + cur_ev[1] + cur_ev[2]) + k_ev * desired_ev;

    if (!dc_gain_enabled && target_grey < 0.9f) dc_gain_enabled = true;
    else if (dc_gain_enabled && target_grey > 1.0f) dc_gain_enabled = false;

    float best_score = 1e9f;
    int best_g = gain_idx, best_t = exposure_time;
    for (int g = std::max(gain_idx - 1, 0); g <= std::min(gain_idx + 1, ANALOG_GAIN_MAX_IDX); g++) {
      float gain = analog_gain(g);
      int t = std::clamp(static_cast<int>(std::round(desired_ev / gain)), EXPOSURE_TIME_MIN, exposure_time_max);
      float score = std::abs(desired_ev - t * gain) + g * (g > 0 ? 6.4f : 0.4f) +
                    (2.0f - static_cast<float>(g) / ANALOG_GAIN_MAX_IDX) * std::abs(g - gain_idx) * 3.0f;
      if (score < best_score) { best_score = score; best_g = g; best_t = t; }
    }
    measured_grey_fraction = grey; target_grey_fraction = target_grey;
    gain_idx = best_g; exposure_time = best_t;
    cur_ev[fid % 3] = exposure_time * total_gain();
    return exposure_time != old_t || gain_idx != old_g;
  }
};

// ---- Media Controller & V4L2 camera device ----

using EntityMap = std::map<std::string, media_entity_desc>;

int open_entity(const EntityMap &entities, const char *name, int flags = O_RDWR) {
  auto it = entities.find(name);
  if (it == entities.end() || !it->second.dev.major) { errno = ENODEV; return -1; }
  return HANDLE_EINTR(open(util::string_format("/dev/char/%u:%u", it->second.dev.major, it->second.dev.minor).c_str(), flags | O_CLOEXEC));
}

bool set_media_link(int fd, const EntityMap &entities, const char *src, uint16_t pad, const char *sink, bool enable) {
  auto s = entities.find(src), k = entities.find(sink);
  if (s == entities.end() || k == entities.end()) return false;
  media_link_desc link = {};
  link.source.entity = s->second.id; link.source.index = pad;
  link.sink.entity = k->second.id; link.flags = enable ? MEDIA_LNK_FL_ENABLED : 0;
  return ioctl(fd, MEDIA_IOC_SETUP_LINK, &link) == 0;
}

void reset_media_graph(int fd, EntityMap &entities) {
  entities.clear();
  media_entity_desc ent = {};
  for (ent.id = MEDIA_ENT_ID_FLAG_NEXT; ioctl(fd, MEDIA_IOC_ENUM_ENTITIES, &ent) == 0; ent.id |= MEDIA_ENT_ID_FLAG_NEXT) {
    entities[ent.name] = ent;
    if (strncmp(ent.name, "msm_csiphy", 10) && strncmp(ent.name, "msm_csid", 8)) continue;
    std::vector<media_link_desc> links(ent.links);
    media_links_enum desc = {.entity = ent.id, .links = links.data()};
    if (ioctl(fd, MEDIA_IOC_ENUM_LINKS, &desc) < 0) continue;
    for (auto &link : links) {
      if ((link.flags & (MEDIA_LNK_FL_ENABLED | MEDIA_LNK_FL_IMMUTABLE)) == MEDIA_LNK_FL_ENABLED) {
        link.flags &= ~MEDIA_LNK_FL_ENABLED;
        ioctl(fd, MEDIA_IOC_SETUP_LINK, &link);
      }
    }
  }
}

bool set_subdev_fmt(int fd, uint32_t pad, uint32_t w, uint32_t h, uint32_t code) {
  v4l2_subdev_format fmt = {.which = V4L2_SUBDEV_FORMAT_ACTIVE, .pad = pad};
  fmt.format = {.width = w, .height = h, .code = code, .field = V4L2_FIELD_NONE};
  return ioctl(fd, VIDIOC_SUBDEV_S_FMT, &fmt) == 0 && fmt.format.code == code && fmt.format.width == w && fmt.format.height == h;
}

struct ActiveCamera {
  const CameraRoute &route;
  bool enabled = false, streaming = false, links_enabled = false, publish = true;
  int video_fd = -1, sensor_fd = -1, n_bufs = VIPC_BUFFER_COUNT, next_queue_idx = 0;
  std::vector<VisionBuf *> vipc_buffers;
  uint32_t stride = 0, uv_offset = 0, yuv_size = 0;
  uint64_t readout_time_ns = 0, last_frame_ns = 0, last_capture_eof = 0, last_capture_ts = 0;
  AutoExposure ae;
  Rect ae_rect = {};
  uint32_t frame_id = 0;
  VisionIpcServer *vipc = nullptr;
  std::unique_ptr<PubMaster> pm;

  explicit ActiveCamera(const CameraRoute &r) : route(r), enabled(!getenv(r.disable_env)) {}
  ~ActiveCamera() { close_cam(nullptr); }

  void close_cam(const EntityMap *entities) {
    if (video_fd >= 0) {
      if (streaming) { enum v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE; ioctl(video_fd, VIDIOC_STREAMOFF, &t); streaming = false; }
      close(video_fd); video_fd = -1;
    }
    if (sensor_fd >= 0) { close(sensor_fd); sensor_fd = -1; }
    if (links_enabled && entities) {
      if (int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC); mfd >= 0) {
        set_media_link(mfd, *entities, route.csid, ONE_PIX_CSID_SOURCE_PAD, route.vfe, false);
        set_media_link(mfd, *entities, route.csiphy, 1, route.csid, false);
        close(mfd);
      }
      links_enabled = false;
    }
    vipc_buffers.clear();
  }

  bool fail_open(const EntityMap &entities, const char *msg) {
    LOGE("cam %d: %s", route.cam_num, msg);
    close_cam(&entities);
    enabled = false;
    return false;
  }

  bool open_cam(const EntityMap &entities, VisionIpcServer *v) {
    if (!enabled) return false;
    vipc = v;
    auto lane_cfg = util::read_file(util::string_format("/sys/bus/i2c/devices/%d-0036/of_node/port/endpoint/data-lanes", route.i2c_bus));
    if (lane_cfg.size() != static_cast<size_t>(route.lanes) * sizeof(uint32_t)) return fail_open(entities, "CSI-2 lane count mismatch");
    if (!entities.count(route.csiphy) || !entities.count(route.csid) || !entities.count(route.vfe)) return fail_open(entities, "CAMSS route unavailable");

    video_fd = open_entity(entities, route.video, O_RDWR | O_NONBLOCK);
    sensor_fd = open_entity(entities, route.sensor, O_RDWR);
    if (video_fd < 0 || sensor_fd < 0) return fail_open(entities, "failed to open video/sensor device");

    int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC);
    bool ok = mfd >= 0 && set_media_link(mfd, entities, route.csiphy, 1, route.csid, true) &&
              set_media_link(mfd, entities, route.csid, ONE_PIX_CSID_SOURCE_PAD, route.vfe, true);
    if (mfd >= 0) close(mfd);
    if (!ok) return fail_open(entities, "failed to enable media links");
    links_enabled = true;

    auto cfg_subdev = [&](const char *name, uint32_t p0, uint32_t p1) {
      int fd = open_entity(entities, name);
      bool r = fd >= 0 && set_subdev_fmt(fd, p0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12) &&
               set_subdev_fmt(fd, p1, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
      if (fd >= 0) close(fd);
      return r;
    };
    ok = cfg_subdev(route.csiphy, 0, 1) && cfg_subdev(route.csid, 0, ONE_PIX_CSID_SOURCE_PAD) &&
         set_subdev_fmt(sensor_fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
    if (int fd = open_entity(entities, route.vfe); ok && fd >= 0) {
      v4l2_subdev_selection sel = {.which = V4L2_SUBDEV_FORMAT_ACTIVE, .pad = 0, .target = V4L2_SEL_TGT_COMPOSE, .r = {0, 0, OUT_WIDTH, OUT_HEIGHT}};
      ok = set_subdev_fmt(fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12) &&
           ioctl(fd, VIDIOC_SUBDEV_S_SELECTION, &sel) == 0 &&
           set_subdev_fmt(fd, 1, OUT_WIDTH, OUT_HEIGHT, MEDIA_BUS_FMT_YUYV8_1_5X8);
      close(fd);
    } else {
      ok = false;
    }

    auto [s, yh, _, sz] = get_nv12_info(OUT_WIDTH, OUT_HEIGHT);
    stride = s; yuv_size = sz; uv_offset = s * yh;
    v4l2_format vfmt = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};
    vfmt.fmt.pix_mp = {.width = OUT_WIDTH, .height = OUT_HEIGHT, .pixelformat = V4L2_PIX_FMT_NV12, .num_planes = 1};
    vfmt.fmt.pix_mp.plane_fmt[0] = {.sizeimage = stride * OUT_HEIGHT * 3 / 2, .bytesperline = stride};
    ok &= ioctl(video_fd, VIDIOC_S_FMT, &vfmt) == 0 && vfmt.fmt.pix_mp.pixelformat == V4L2_PIX_FMT_NV12 &&
          vfmt.fmt.pix_mp.plane_fmt[0].bytesperline == stride && vfmt.fmt.pix_mp.width == OUT_WIDTH && vfmt.fmt.pix_mp.height == OUT_HEIGHT;
    if (!ok) return fail_open(entities, "failed to configure V4L2 formats");

    const uint32_t init_vts = (route.driver ? OS04_DRIVER_VTS : OS04_20FPS_VTS) - (frame_sync_enabled() ? 4 : 0);
    ae.init(route.cam_num, static_cast<int>(init_vts - 8), route.driver ? 150.0f : 150.0f * 354.0f / 340.0f);
    readout_time_ns = route.driver ? 32934000ULL : 34234000ULL;
    ae_rect = get_exposure_rect(route.cam_num, route.focal_len / PIXEL_SIZE_MM / OUT_SCALE, OUT_WIDTH, OUT_HEIGHT);
    frame_id = route.stream_type == VISION_STREAM_WIDE_ROAD ? 1 : 0;

    PendingCtrls init_ctrls = {.has_vts = true, .has_exp = true, .vts = init_vts, .exposure = ae.exposure_time, .gain_reg = ANALOG_GAINS_REG[ae.gain_idx]};
    if (!apply_v4l2_ctrls(sensor_fd, init_ctrls)) return fail_open(entities, "failed to stage V4L2 sensor controls");

    v->create_buffers_with_sizes(route.stream_type, VIPC_BUFFER_COUNT, OUT_WIDTH, OUT_HEIGHT, yuv_size, stride, uv_offset);
    v4l2_requestbuffers req = {.count = VIPC_BUFFER_COUNT, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_DMABUF};
    if (ioctl(video_fd, VFE_SET_UV_OFFSET, &uv_offset) != 0 || ioctl(video_fd, VIDIOC_REQBUFS, &req) != 0 || static_cast<int>(req.count) != VIPC_BUFFER_COUNT) {
      return fail_open(entities, "failed to configure zero-copy DMABUF ring");
    }
    n_bufs = req.count;
    vipc_buffers.resize(n_bufs);
    for (int i = 0; i < n_bufs; i++) vipc_buffers[i] = v->get_buffer(route.stream_type, i);
    pm = std::make_unique<PubMaster>(std::vector<const char *>{route.publish_name});
    LOG("cam %d: opened direct V4L2 (%ux%u stride=%u uv_off=%u)", route.cam_num, OUT_WIDTH, OUT_HEIGHT, stride, uv_offset);
    return true;
  }

  bool queue_frame(int idx) {
    v4l2_plane plane = {.length = yuv_size};
    plane.m.fd = vipc_buffers[idx]->fd;
    v4l2_buffer buf = {.index = static_cast<uint32_t>(idx), .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_DMABUF, .length = 1};
    buf.m.planes = &plane;
    return HANDLE_EINTR(ioctl(video_fd, VIDIOC_QBUF, &buf)) == 0;
  }
  void queue_all() {
    for (int i = 0; i < kVfeQueueDepth; i++) queue_frame(i);
    next_queue_idx = kVfeQueueDepth % n_bufs;
  }
  void queue_next() {
    queue_frame(next_queue_idx);
    next_queue_idx = (next_queue_idx + 1) % n_bufs;
  }

  bool stream_on(const EntityMap &entities) {
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_STREAMON, &type)) != 0) return fail_open(entities, "VIDIOC_STREAMON failed");
    streaming = true;
    return true;
  }

  int dequeue_frame(uint64_t *ts_out) {
    v4l2_plane plane = {};
    v4l2_buffer buf = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_DMABUF, .length = 1};
    buf.m.planes = &plane;
    if (ioctl(video_fd, VIDIOC_DQBUF, &buf) != 0) return -errno;
    uint64_t ts = static_cast<uint64_t>(buf.timestamp.tv_sec) * 1000000000ULL + static_cast<uint64_t>(buf.timestamp.tv_usec) * 1000ULL;
    if (last_capture_ts && (ts <= last_capture_ts || ts - last_capture_ts > 75000000ULL)) {
      LOGW("cam %d: capture gap %.2f ms seq=%u", route.cam_num, static_cast<int64_t>(ts - last_capture_ts) / 1e6, buf.sequence);
    }
    last_capture_ts = *ts_out = ts;
    return static_cast<int>(buf.index);
  }

  void send_cereal_and_vipc(VisionBuf *vbuf, uint32_t fid, uint64_t sof, uint64_t eof) {
    VisionIpcBufExtra extra = {.frame_id = fid, .timestamp_sof = sof, .timestamp_eof = eof};
    vbuf->set_frame_id(fid);
    vipc->send(vbuf, &extra, false);

    MessageBuilder msg;
    auto framed = (msg.initEvent().*(route.init_state))();
    framed.setFrameId(fid); framed.setRequestId(fid);
    framed.setTimestampEof(eof); framed.setTimestampSof(sof);
    framed.setIntegLines(ae.exposure_time); framed.setGain(ae.total_gain());
    framed.setHighConversionGain(ae.dc_gain_enabled);
    framed.setSensor(cereal::FrameData::ImageSensor::OS04C10);
    framed.setMeasuredGreyFraction(ae.measured_grey_fraction);
    framed.setTargetGreyFraction(ae.target_grey_fraction);
    framed.setExposureValPercent(ae.exposure_val_percent(fid));
    pm->send(route.publish_name, msg);
  }
};

}  // namespace

void camerad_thread() {
  LOG("-- direct V4L2 camerad starting");
  ExitHandler do_exit;

  while (!do_exit) {
    EntityMap entities;
    if (int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC); mfd < 0) {
      LOGE("failed to open /dev/media0: %s", strerror(errno));
      util::sleep_for(500);
      continue;
    } else {
      reset_media_graph(mfd, entities);
      close(mfd);
    }

    VisionIpcServer v("camerad");
    std::vector<std::unique_ptr<ActiveCamera>> cams;
    for (const auto &route : ROUTES) {
      auto cam = std::make_unique<ActiveCamera>(route);
      if (cam->open_cam(entities, &v)) cams.push_back(std::move(cam));
    }
    if (cams.empty()) { LOGE("no cameras available; retrying"); util::sleep_for(1000); continue; }

    for (auto &cam : cams) cam->queue_all();
    for (int i = static_cast<int>(cams.size()) - 1; i >= 0; i--) {
      cams[i]->stream_on(entities);
      if (i > 0) util::sleep_for(10);
    }
    cams.erase(std::remove_if(cams.begin(), cams.end(), [](const auto &c) { return !c->streaming; }), cams.end());
    if (cams.empty()) { LOGE("all cameras failed STREAMON; retrying"); util::sleep_for(1000); continue; }

    v.start_listener();
    LOG("-- direct V4L2 camerad streaming (%zu cameras)", cams.size());

    int road_pos = -1, wide_pos = -1, driver_pos = -1;
    for (int i = 0; i < static_cast<int>(cams.size()); i++) {
      if (cams[i]->route.cam_num == 1) road_pos = i;
      else if (cams[i]->route.cam_num == 0) wide_pos = i;
      else if (cams[i]->route.cam_num == 2) driver_pos = i;
    }

    const bool sync_on = road_pos >= 0 && wide_pos >= 0 && frame_sync_enabled();
    FrameSync sync;
    sync.init(sync_on, driver_pos >= 0);
    if (sync_on) {
      for (int pos : {road_pos, wide_pos, driver_pos}) if (pos >= 0) cams[pos]->publish = false;
      LOGW("frame clock lock enabled");
    }

    int driver_held = 0;
    bool pair_started = false, need_restart = false;
    uint32_t pair_first_id = 0;
    const uint64_t start_ns = nanos_since_boot();
    std::vector<pollfd> pfds(cams.size());
    for (size_t i = 0; i < cams.size(); i++) {
      cams[i]->last_frame_ns = start_ns;
      pfds[i] = {cams[i]->video_fd, POLLIN, 0};
    }

    std::vector<std::pair<size_t, int>> ready;
    std::vector<PendingCtrls> deferred(cams.size());

    while (!do_exit && !need_restart) {
      if (poll(pfds.data(), pfds.size(), 200) < 0) continue;
      const uint64_t poll_now = nanos_since_boot();
      bool has_deferred = false;

      for (int pass = 0; pass < 2; pass++) {
        if (pass == 1 && (!has_deferred || poll(pfds.data(), pfds.size(), 0) <= 0)) break;
        ready.clear();

        // Phase 1: dequeue, phase lock, cache sync, and zero-copy publish
        for (size_t i = 0; i < cams.size(); i++) {
          auto &cam = *cams[i];
          if (pass == 0 && poll_now - cam.last_frame_ns >= CAMERA_RECONNECT_TIMEOUT_NS) {
            LOGE("cam %d stalled 30s; restarting pipeline", cam.route.cam_num);
            need_restart = true; break;
          }
          if (!(pfds[i].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) continue;

          uint64_t ts = 0;
          int buf_idx = (pfds[i].revents & POLLIN) ? cam.dequeue_frame(&ts) : -EIO;
          if (buf_idx < 0) { if (buf_idx != -EAGAIN && buf_idx != -ETIMEDOUT) util::sleep_for(1); continue; }

          const uint64_t now_boot = nanos_since_boot();
          cam.last_frame_ns = now_boot;
          const int64_t sof_raw_ns = monotonic_raw_ns() - static_cast<int64_t>(now_boot - ts) - static_cast<int64_t>(cam.readout_time_ns);
          const int lock_idx = static_cast<int>(i) == road_pos ? FrameSync::ROAD : (static_cast<int>(i) == wide_pos ? FrameSync::WIDE : -1);
          bool publish_after = false;

          if (lock_idx >= 0 && sync.enabled) {
            bool had_vts = deferred[i].has_vts;
            sync.on_frame(lock_idx, sof_raw_ns, deferred[i]);
            if (deferred[i].has_vts && !had_vts) deferred[i].lock_tag = lock_idx;
            if (!pair_started && !sync.acquiring()) {
              const int other_pos = (lock_idx == FrameSync::ROAD) ? wide_pos : road_pos;
              const bool other_delivered = std::llabs(static_cast<int64_t>(ts) - static_cast<int64_t>(cams[other_pos]->last_capture_eof)) < FrameClock::PERIOD_NS / 2;
              uint32_t pair_id = other_delivered ? cams[other_pos]->frame_id : (cam.frame_id + 1);
              if (driver_pos >= 0 && cams[driver_pos]->last_capture_eof != 0) {
                const int64_t lag = FrameClock::PERIOD_NS / 2 + static_cast<int64_t>(cams[driver_pos]->readout_time_ns) - static_cast<int64_t>(cam.readout_time_ns);
                const int64_t since_drv = static_cast<int64_t>(ts) - static_cast<int64_t>(cams[driver_pos]->last_capture_eof);
                pair_id = cams[driver_pos]->frame_id + static_cast<uint32_t>(static_cast<int32_t>(std::lround(static_cast<double>(since_drv + lag) / FrameClock::PERIOD_NS)));
              }
              cam.frame_id = pair_id - 1;
              if (other_delivered) { cams[other_pos]->frame_id = pair_id; publish_after = true; }
              else { cams[other_pos]->frame_id = pair_id - 1; cams[road_pos]->publish = cams[wide_pos]->publish = true; }
              pair_started = true; pair_first_id = pair_id + (publish_after ? 1 : 0);
              LOGW("frame clock publishing road/wide from frame %u", pair_first_id);
            }
          } else if (static_cast<int>(i) == driver_pos && sync.enabled) {
            bool had_vts = deferred[i].has_vts;
            const int64_t phase = sync.on_driver_frame(sof_raw_ns, deferred[i]);
            if (deferred[i].has_vts && !had_vts) deferred[i].lock_tag = 2;
            if (!cam.publish) {
              const bool drv_ready = sync.driver.locked && pair_started && cam.frame_id + 1 >= pair_first_id;
              if (drv_ready || sync.driver.failed || ++driver_held >= 2 * FrameSync::ACQUIRE_TIMEOUT_FRAMES) {
                cam.publish = true;
                if (drv_ready) LOGW("driver locked; publishing from frame %u", cam.frame_id + 1);
                else LOGW("driver unlocked (phase %.3f ms); publishing", phase / 1e6);
              }
            }
          }

          if (sync.enabled && cam.publish && cam.last_capture_eof != 0) {
            int64_t periods = static_cast<int64_t>(std::lround(static_cast<double>(static_cast<int64_t>(ts) - static_cast<int64_t>(cam.last_capture_eof)) / FrameClock::PERIOD_NS));
            if (periods > 1 && periods < 100) {
              cam.frame_id += static_cast<uint32_t>(periods - 1);
              LOGW("cam %d lost %lld frame(s)", cam.route.cam_num, static_cast<long long>(periods - 1));
            }
          }
          cam.last_capture_eof = ts;
          const uint32_t fid = ++cam.frame_id;
          const uint64_t sof = ts > cam.readout_time_ns ? ts - cam.readout_time_ns : 0;
          VisionBuf *vbuf = cam.vipc_buffers[buf_idx];
          vbuf->sync(VISIONBUF_SYNC_FROM_DEVICE);
          if (cam.publish) cam.send_cereal_and_vipc(vbuf, fid, sof, ts);
          if (publish_after) cams[road_pos]->publish = cams[wide_pos]->publish = true;
          ready.push_back({i, buf_idx});
        }
        if (need_restart) break;

        // Phase 2: AE histogram and QBUF requeue
        for (auto [idx, buf_idx] : ready) {
          auto &cam = *cams[idx];
          const float grey = calculate_exposure_value_fast(static_cast<const uint8_t *>(cam.vipc_buffers[buf_idx]->addr), static_cast<int>(cam.stride), cam.ae_rect, cam.route.driver ? 4 : 2);
          if (cam.ae.update(grey, cam.frame_id)) {
            deferred[idx].has_exp = true;
            deferred[idx].exposure = cam.ae.exposure_time;
            deferred[idx].gain_reg = ANALOG_GAINS_REG[cam.ae.gain_idx];
          }
          cam.queue_next();
          has_deferred |= !deferred[idx].empty();
        }
      }

      // Phase 3: flush deferred V4L2 controls after frame delivery
      if (has_deferred) {
        for (size_t i = 0; i < cams.size(); i++) {
          if (deferred[i].empty()) continue;
          if (!apply_v4l2_ctrls(cams[i]->sensor_fd, deferred[i])) {
            if (deferred[i].lock_tag == 0) sync.cam[0].fail("VBLANK");
            else if (deferred[i].lock_tag == 1) sync.cam[1].fail("VBLANK");
            else if (deferred[i].lock_tag == 2) sync.driver.fail("VBLANK");
          }
          deferred[i].clear();
        }
      }
    }

    for (auto &cam : cams) cam->close_cam(&entities);
    cams.clear();
    if (need_restart) util::sleep_for(200);
  }
  LOG("-- direct V4L2 camerad stopped");
}
