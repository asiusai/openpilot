// Direct mainline Linux V4L2 / Media Controller camera pipeline for Asius v0
// (Dragon Q6A: 3x OS04C10 + Qualcomm CAMSS VFE175 PIX zero-copy NV12).
//
// Uses standard V4L2 subdev formats, standard V4L2 sensor controls
// (V4L2_CID_VBLANK, V4L2_CID_EXPOSURE, V4L2_CID_ANALOGUE_GAIN) via
// VIDIOC_S_EXT_CTRLS, kernel default ISP tuning, and zero-copy DMABUF capture
// directly into VisionIPC buffers.

#include "system/camerad/cameras/camera_common.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <linux/media.h>
#include <linux/media-bus-format.h>
#include <linux/v4l2-subdev.h>
#include <linux/videodev2.h>

#include <algorithm>
#include <atomic>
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

constexpr uint32_t FRAME_WIDTH = 2688;
constexpr uint32_t FRAME_HEIGHT = 1520;
constexpr uint32_t OUT_SCALE = 2;
constexpr uint32_t OUT_WIDTH = FRAME_WIDTH / OUT_SCALE;
constexpr uint32_t OUT_HEIGHT = FRAME_HEIGHT / OUT_SCALE;
constexpr float PIXEL_SIZE_MM = 0.002f;

constexpr uint16_t ONE_PIX_CSID_SOURCE_PAD = 4;
constexpr int kVfeQueueDepth = 4;
constexpr uint64_t CAMERA_RECONNECT_TIMEOUT_NS = 30000000000ULL;

constexpr uint32_t OS04_20FPS_VTS = 2270;
constexpr uint32_t OS04_SYNC_BASE_VTS = OS04_20FPS_VTS - 4;
constexpr uint32_t OS04_DRIVER_VTS = 2360;
constexpr uint32_t OS04_DRIVER_SYNC_BASE_VTS = OS04_DRIVER_VTS - 4;

constexpr int EXPOSURE_TIME_MIN = 2;
constexpr int ANALOG_GAIN_MIN_IDX = 0;
constexpr int ANALOG_GAIN_REC_IDX = 0;
constexpr int ANALOG_GAIN_MAX_IDX = 0x28;
constexpr float ANALOG_GAIN_COST_DELTA = -1.0f;
constexpr float ANALOG_GAIN_COST_LOW = 0.4f;
constexpr float ANALOG_GAIN_COST_HIGH = 6.4f;
constexpr float DC_GAIN_FACTOR = 1.0f;
constexpr int DC_GAIN_MIN_WEIGHT = 1;
constexpr int DC_GAIN_MAX_WEIGHT = 1;
constexpr float DC_GAIN_ON_GREY = 0.9f;
constexpr float DC_GAIN_OFF_GREY = 1.0f;
constexpr float TARGET_GREY_FACTOR = 0.01f;

constexpr float ANALOG_GAINS[55] = {
  1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f, 1.3125f, 1.375f, 1.4375f, 1.5f, 1.5625f, 1.6875f,
  1.8125f, 1.9375f, 2.0f, 2.125f, 2.25f, 2.375f, 2.5f, 2.625f, 2.75f, 2.875f, 3.0f,
  3.125f, 3.375f, 3.625f, 3.875f, 4.0f, 4.25f, 4.5f, 4.75f, 5.0f, 5.25f, 5.5f,
  5.75f, 6.0f, 6.25f, 6.5f, 7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 9.5f, 10.0f,
  10.5f, 11.0f, 11.5f, 12.0f, 12.5f, 13.0f, 13.5f, 14.0f, 14.5f, 15.0f, 15.5f,
};

constexpr int32_t ANALOG_GAINS_REG[55] = {
  0x080, 0x088, 0x090, 0x098, 0x0A0, 0x0A8, 0x0B0, 0x0B8, 0x0C0, 0x0C8, 0x0D8,
  0x0E8, 0x0F8, 0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
  0x190, 0x1B0, 0x1D0, 0x1F0, 0x200, 0x220, 0x240, 0x260, 0x280, 0x2A0, 0x2C0,
  0x2E0, 0x300, 0x320, 0x340, 0x380, 0x3C0, 0x400, 0x440, 0x480, 0x4C0, 0x500,
  0x540, 0x580, 0x5C0, 0x600, 0x640, 0x680, 0x6C0, 0x700, 0x740, 0x780, 0x7C0,
};

// Narrow-road 8 mm lens vignetting mesh (DMI banks 14 & 15 on VFE175).
constexpr uint32_t VIGNETTING_LUT[221] = {
  0x01064832, 0x00da26d1, 0x00bb25d9, 0x00aac556, 0x00a06503, 0x009a64d3, 0x009744ba, 0x009744ba, 0x009a24d1, 0x00a00500, 0x00aa2551, 0x00ba45d2, 0x00d826c1, 0x01040820, 0x013729b9, 0x0171ab8d, 0x01b36d9b,
  0x00eee777, 0x00c2c616, 0x00ae2571, 0x009fe4ff, 0x0096e4b7, 0x0090e487, 0x008d446a, 0x008d2469, 0x0090a485, 0x009684b4, 0x009f64fb, 0x00ad456a, 0x00c1a60d, 0x00eca765, 0x011fc8fe, 0x015a4ad2, 0x019c0ce0,
  0x00dee6f7, 0x00b9c5ce, 0x00a5652b, 0x009964cb, 0x00904482, 0x00892449, 0x0085842c, 0x0085642b, 0x0088e447, 0x008fe47f, 0x0098e4c7, 0x00a4c526, 0x00b8a5c5, 0x00dc86e4, 0x010fc87e, 0x014a2a51, 0x018c0c60,
  0x00d626b1, 0x00b4e5a7, 0x00a1e50f, 0x0095e4af, 0x008c2461, 0x00850428, 0x0081640b, 0x0081440a, 0x0084a425, 0x008ba45d, 0x009564ab, 0x00a1450a, 0x00b3c59e, 0x00d3e69f, 0x01070838, 0x01418a0c, 0x01834c1a,
  0x00d4c6a6, 0x00b425a1, 0x00a1450a, 0x009544aa, 0x008b645b, 0x00844422, 0x0080a405, 0x0080a405, 0x00840420, 0x008b0458, 0x0094c4a6, 0x00a0a505, 0x00b30598, 0x00d26693, 0x0105a82d, 0x01402a01, 0x0181ec0f,
  0x00daa6d5, 0x00b765bb, 0x00a3c51e, 0x0097a4bd, 0x008e4472, 0x00872439, 0x0083841c, 0x0083641b, 0x0086e437, 0x008de46f, 0x009724b9, 0x00a30518, 0x00b665b3, 0x00d866c3, 0x010b885c, 0x01460a30, 0x0187ec3f,
  0x00e80740, 0x00bec5f6, 0x00aa6553, 0x009d24e9, 0x009404a0, 0x008d846c, 0x0089e44f, 0x0089e44f, 0x008d446a, 0x0093c49e, 0x009ca4e5, 0x00a9854c, 0x00bdc5ee, 0x00e5a72d, 0x0118c8c6, 0x01534a9a, 0x01952ca9,
  0x00fca7e5, 0x00d06683, 0x00b5c5ae, 0x00a5852c, 0x009c84e4, 0x009664b3, 0x0093649b, 0x0093449a, 0x009624b1, 0x009c24e1, 0x00a50528, 0x00b4e5a7, 0x00ce8674, 0x00fa47d2, 0x012d696b, 0x0167eb3f, 0x01a9cd4e,
  0x011888c4, 0x00ec6763, 0x00c7863c, 0x00b4e5a7, 0x00a8a545, 0x00a1c50e, 0x009ec4f6, 0x009ea4f5, 0x00a1a50d, 0x00a82541, 0x00b445a2, 0x00c5e62f, 0x00ea6753, 0x011648b2, 0x01496a4b, 0x0183ec1f, 0x01c5ae2d,
  0x013bc9de, 0x010fa87d, 0x00eac756, 0x00cd466a, 0x00bc25e1, 0x00b405a0, 0x00afc57e, 0x00afa57d, 0x00b3a59d, 0x00bbc5de, 0x00cc0660, 0x00e92749, 0x010da86d, 0x013989cc, 0x016cab65, 0x01a72d39, 0x01e8ef47,
  0x01666b33, 0x013a49d2, 0x011568ab, 0x00f7e7bf, 0x00e1c70e, 0x00d2e697, 0x00cb665b, 0x00cb2659, 0x00d26693, 0x00e0c706, 0x00f6a7b5, 0x0113c89e, 0x013849c2, 0x01642b21, 0x01974cba, 0x01d1ce8e, 0x0213909c,
  0x01986cc3, 0x016c2b61, 0x01476a3b, 0x0129e94f, 0x0113a89d, 0x0104c826, 0x00fd47ea, 0x00fd27e9, 0x01044822, 0x0112c896, 0x0128a945, 0x0145ca2e, 0x016a4b52, 0x01960cb0, 0x01c92e49, 0x0203b01d, 0x0245922c,
  0x01d1ae8d, 0x01a58d2c, 0x0180ac05, 0x01632b19, 0x014cea67, 0x013e29f1, 0x013689b4, 0x013669b3, 0x013d89ec, 0x014c0a60, 0x0161eb0f, 0x017f0bf8, 0x01a38d1c, 0x01cf4e7a, 0x02029014, 0x023d11e8, 0x027ed3f6,
};

struct VfeRegWrite {
  uint32_t offset;
  uint32_t value;
};

struct VfeWriteRegsCmd {
  uint64_t regs;
  uint32_t count;
  uint32_t pad;
};

struct VfeDmiCmd {
  uint32_t dmi_cfg_offset;
  uint8_t ram_select;
  uint8_t pad[3];
  uint32_t count;
  uint64_t data;
};

#define VFE_IOC_MAGIC '#'
#define VFE_WRITE_REGS _IOW(VFE_IOC_MAGIC, 1, struct VfeWriteRegsCmd)
#define VFE_WRITE_DMI _IOW(VFE_IOC_MAGIC, 2, struct VfeDmiCmd)
#define VFE_REG_UPDATE _IO(VFE_IOC_MAGIC, 6)
#define VFE_SET_UV_OFFSET _IOW(VFE_IOC_MAGIC, 10, uint32_t)

struct CameraRoute {
  int cam_num;
  VisionStreamType stream_type;
  const char *publish_name;
  cereal::FrameData::Builder (cereal::Event::Builder::*init_state)();
  const char *disable_env;
  const char *csiphy;
  const char *csid;
  const char *vfe;
  const char *video;
  const char *sensor;
  int i2c_bus;
  int lanes;
  float focal_len;
  bool vignetting;
  bool driver;
};

constexpr CameraRoute ROUTES[3] = {
  {0, VISION_STREAM_WIDE_ROAD, "wideRoadCameraState", &cereal::Event::Builder::initWideRoadCameraState,
   "DISABLE_WIDE_ROAD", "msm_csiphy3", "msm_csid1", "msm_vfe1_pix", "msm_vfe1_video3", "os04c10 20-0036",
   20, 2, 1.71f, false, false},
  {1, VISION_STREAM_NARROW_ROAD, "narrowRoadCameraState", &cereal::Event::Builder::initNarrowRoadCameraState,
   "DISABLE_ROAD", "msm_csiphy2", "msm_csid0", "msm_vfe0_pix", "msm_vfe0_video3", "os04c10 18-0036",
   18, 2, 8.0f, true, false},
  {2, VISION_STREAM_CABIN, "cabinCameraState", &cereal::Event::Builder::initCabinCameraState,
   "DISABLE_DRIVER", "msm_csiphy0", "msm_csid2", "msm_vfe2_pix", "msm_vfe2_video3", "os04c10 16-0036",
   16, 4, 1.71f, false, true},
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
  bool has_vts = false;
  uint32_t vts = 0;
  bool has_exp = false;
  int32_t exposure = 0;
  int32_t gain_reg = 0;
  int lock_tag = -1;

  bool empty() const { return !has_vts && !has_exp; }
  void clear() { has_vts = false; has_exp = false; lock_tag = -1; }
};

bool apply_v4l2_ctrls(int sensor_fd, const PendingCtrls &p) {
  if (sensor_fd < 0 || p.empty()) return true;
  struct v4l2_ext_control ctrls[3] = {};
  uint32_t count = 0;
  if (p.has_vts) {
    ctrls[count].id = V4L2_CID_VBLANK;
    ctrls[count].value = static_cast<int32_t>(p.vts) - static_cast<int32_t>(FRAME_HEIGHT);
    count++;
  }
  if (p.has_exp) {
    ctrls[count].id = V4L2_CID_EXPOSURE;
    ctrls[count].value = p.exposure;
    count++;
    ctrls[count].id = V4L2_CID_ANALOGUE_GAIN;
    ctrls[count].value = p.gain_reg;
    count++;
  }
  struct v4l2_ext_controls ext = {};
  ext.which = V4L2_CTRL_WHICH_CUR_VAL;
  ext.count = count;
  ext.controls = ctrls;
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

struct SyncMode {
  uint32_t base_vts;
  double line_ns;
  double rate;
};

constexpr SyncMode ROAD_SYNC_MODE = {OS04_SYNC_BASE_VTS, 22025.0, 3.6};
constexpr SyncMode DRIVER_SYNC_MODE = {OS04_DRIVER_SYNC_BASE_VTS, 21170.0, 7.0};

class FrameClockLock {
public:
  static constexpr int64_t TRACK_ENTER_NS = 150000;
  static constexpr int64_t LOST_NS = 1500000;
  static constexpr int64_t ADVANCE_MAX_NS = 1500000;
  static constexpr double JUMP_GATE_NS = 200000.0;
  static constexpr int MAX_WINDOW = 40;

  const char *name = "";
  bool failed = false;
  bool locked = false;
  double rate = 3.6;
  int64_t offset_ns = 0;
  int64_t window_phase_ns = 0;
  int steps = 0;
  int frames = 0;

  void init(const char *n, const SyncMode &m, int64_t off_ns) {
    name = n;
    base_vts = m.base_vts;
    vts_lo = m.base_vts & 0xff;
    max_lines = static_cast<int>(0xff - vts_lo);
    line_ns = m.line_ns;
    rate = m.rate;
    offset_ns = off_ns;
  }

  void delay(int64_t ns, int skip) {
    delay_lines = static_cast<int>(std::lround(ns / line_ns));
    settle = skip;
    acq_n = 0;
    steps++;
  }

  void fail(const char *what) {
    LOGE("frame clock: %s %s write failed; lock disabled", name, what);
    failed = true;
  }

  void on_frame(bool have_phase, int64_t phase_ns, PendingCtrls &pending) {
    if (failed) return;
    frames++;
    if (have_phase) {
      if (tracking) track(phase_ns);
      else acquire(phase_ns);
    }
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
      uint32_t vts = static_cast<uint32_t>(static_cast<int>(base_vts) + n + delay_lines);
      long_frame = delay_lines > 0;
      delay_lines = 0;
      pending.has_vts = true;
      pending.vts = vts;
      written_lines = n;
    } else if (n != written_lines) {
      pending.has_vts = true;
      pending.vts = static_cast<uint32_t>(static_cast<int>(base_vts) + n);
      written_lines = n;
    }
  }

private:
  struct Gains {
    int window;
    double phase;
    double rate;
    double max_lines;
    double max_rate_step;
  };

  static Gains gains(int windows_done) {
    if (windows_done < 3) return {8, 0.6, 0.6, 40.0, 2.0};
    if (windows_done < 13) return {20, 0.5, 0.4, 12.0, 0.15};
    return {MAX_WINDOW, 0.3, 0.2, 4.0, 0.03};
  }

  void acquire(int64_t phase_ns) {
    if (settle > 0) { settle--; return; }
    acq_min = acq_n == 0 ? phase_ns : std::min(acq_min, phase_ns);
    acq_n++;
    window_phase_ns = acq_min;
    if (acq_n < 2) return;
    if (std::llabs(acq_min) <= TRACK_ENTER_NS) {
      tracking = true;
      window_n = windows = gated = 0;
      have_prev = false;
      corr = 0.0;
      if (!locked) {
        locked = true;
        LOGW("frame clock: %s locked, phase %.3f ms after %d frames, %d steps",
             name, acq_min / 1e6, frames, steps);
      }
      return;
    }
    if (acq_n < 4) return;
    if (acq_min > 0 && acq_min <= ADVANCE_MAX_NS) {
      advance_frames = std::max(1, static_cast<int>(std::lround(acq_min / (rate * line_ns))));
      settle = advance_frames + 1;
      acq_n = 0;
      steps++;
      return;
    }
    delay(acq_min < 0 ? -acq_min : FrameClock::PERIOD_NS - acq_min, 1);
  }

  void track(int64_t phase_ns) {
    const Gains g = gains(windows);
    window[window_n++] = phase_ns;
    if (window_n == g.window / 2) {
      lines_half = lines_since_mid;
      frames_half = frames_since_mid;
    }
    if (window_n < g.window) return;
    std::nth_element(window, window + g.window / 5, window + g.window);
    const int64_t m = window[g.window / 5];
    window_phase_ns = m;
    window_n = 0;
    windows++;
    if (std::llabs(m) > LOST_NS) {
      LOGW("frame clock: %s lost the clock, phase %.3f ms; acquiring again", name, m / 1e6);
      tracking = false;
      acq_n = 0;
      return;
    }
    const double phase_lines = m / line_ns;
    if (have_prev && frames_half > 0) {
      const double rate_est = (lines_half - (phase_lines - prev_phase_lines)) / frames_half;
      const double jump_ns = (rate - rate_est) * frames_half * line_ns;
      if (windows > 3 && std::abs(jump_ns) > JUMP_GATE_NS && gated < 2) {
        gated++;
        corr = 0.0;
        return;
      }
      rate = std::clamp(rate + std::clamp(g.rate * (rate_est - rate), -g.max_rate_step, g.max_rate_step), 0.5, 30.0);
    }
    gated = 0;
    have_prev = true;
    prev_phase_lines = phase_lines;
    lines_since_mid -= lines_half;
    frames_since_mid -= frames_half;
    corr = -std::clamp(g.phase * phase_lines, -g.max_lines, g.max_lines) / gains(windows).window;
  }

  uint32_t base_vts = OS04_SYNC_BASE_VTS;
  uint32_t vts_lo = 0;
  int max_lines = 0;
  double line_ns = 22025.0;
  bool tracking = false;
  bool long_frame = false;
  int written_lines = 0;
  double acc = 0.0;
  double corr = 0.0;
  int delay_lines = 0;
  int advance_frames = 0;
  int settle = 0;
  int64_t acq_min = 0;
  int acq_n = 0;
  int64_t window[MAX_WINDOW] = {};
  int window_n = 0;
  int windows = 0;
  int gated = 0;
  bool have_prev = false;
  double prev_phase_lines = 0.0;
  int lines_since_mid = 0;
  int frames_since_mid = 0;
  int lines_half = 0;
  int frames_half = 0;
};

class FrameSync {
public:
  static constexpr int ROAD = 0, WIDE = 1;
  static constexpr int START_SAMPLES = 2;
  static constexpr int ACQUIRE_TIMEOUT_FRAMES = 160;

  bool enabled = false;
  bool have_driver = false;
  bool timed_out = false;
  FrameClock clock;
  FrameClockLock cam[2];
  FrameClockLock driver;

  void init(bool en, bool has_drv) {
    enabled = en;
    have_driver = has_drv;
    cam[ROAD].init("road", ROAD_SYNC_MODE, 0);
    cam[WIDE].init("wide", ROAD_SYNC_MODE, 0);
    driver.init("driver", DRIVER_SYNC_MODE, FrameClock::PERIOD_NS / 2);
  }

  bool acquiring() const {
    if (!enabled || timed_out || cam[ROAD].failed || cam[WIDE].failed) return false;
    const bool driver_ready = !have_driver || driver.locked || driver.failed;
    return !(cam[ROAD].locked && cam[WIDE].locked && driver_ready);
  }

  void on_frame(int which, int64_t sof_raw_ns, PendingCtrls &pending) {
    if (!enabled) return;
    frames++;
    const bool started = clock.started();
    if (!started) {
      const int64_t P = FrameClock::PERIOD_NS;
      sof[which] = seen[which] ? std::min(sof[which] + P, sof_raw_ns) : sof_raw_ns;
      seen[which]++;
      if (seen[ROAD] >= START_SAMPLES && seen[WIDE] >= START_SAMPLES) {
        int64_t d = (sof[ROAD] - sof[WIDE]) % P;
        if (d > P / 2) d -= P;
        if (d <= -P / 2) d += P;
        const int later = d >= 0 ? ROAD : WIDE;
        clock.t0 = sof[later];
        cam[1 - later].delay(std::llabs(d), 1 - later == which ? 1 : 2);
        LOGW("frame clock started on the %s camera; road minus wide %.3f ms",
             later == ROAD ? "road" : "wide", d / 1e6);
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
  int frames = 0;
  int seen[2] = {};
  int64_t sof[2] = {};
};

// ---- Auto-exposure & 4-way unrolled ARM64 luminance histogram ----

float exposure_score(float desired_ev, int exp_t, int exp_g_idx, float exp_gain, int gain_idx) {
  float score = std::abs(desired_ev - (exp_t * exp_gain));
  float m = exp_g_idx > ANALOG_GAIN_REC_IDX ? ANALOG_GAIN_COST_HIGH : ANALOG_GAIN_COST_LOW;
  score += std::abs(exp_g_idx - ANALOG_GAIN_REC_IDX) * m;
  score += ((1.0f - ANALOG_GAIN_COST_DELTA) +
            ANALOG_GAIN_COST_DELTA * (exp_g_idx - ANALOG_GAIN_MIN_IDX) /
            static_cast<float>(ANALOG_GAIN_MAX_IDX - ANALOG_GAIN_MIN_IDX)) *
           std::abs(exp_g_idx - gain_idx) * 3.0f;
  return score;
}

Rect get_exposure_rect(int cam_num, float fl_pix, int width, int height) {
  struct Target { int top, width, height; float focal_length; };
  constexpr Target targets[] = {
    {400, 1734, 524, 567.0f},
    {160, 1734, 986, 2648.0f},
    {242, 1736, 906, 567.0f},
  };
  const auto &t = targets[std::clamp(cam_num, 0, 2)];
  const float scale = fl_pix / t.focal_length;
  const int half_w = static_cast<int>(scale * t.width / 2);
  const int above_c = static_cast<int>(scale * (1208 / 2 - t.top));
  int x = std::max(0, width / 2 - half_w);
  int y = std::max(0, height / 2 - above_c);
  int w = std::min(static_cast<int>(scale * t.width), width / 2 + half_w);
  int h = std::min(static_cast<int>(scale * t.height), height / 2 + above_c);
  w = std::min(std::max(0, w), width - x);
  h = std::min(std::max(0, h), height - y);
  return {x, y, w, h};
}

float calculate_exposure_value_fast(const uint8_t * __restrict pix_ptr, int stride, Rect ae, int x_skip, int y_skip) {
  if (ae.w <= 0 || ae.h <= 0 || x_skip <= 0 || y_skip <= 0) return 0.0f;
  uint32_t h0[256] = {0}, h1[256] = {0}, h2[256] = {0}, h3[256] = {0};
  const int y_end = ae.y + ae.h;
  const int x_end = ae.x + ae.w;
  const uint32_t n_rows = static_cast<uint32_t>((ae.h + y_skip - 1) / y_skip);
  const uint32_t n_cols = static_cast<uint32_t>((ae.w + x_skip - 1) / x_skip);
  const uint32_t lum_total = n_rows * n_cols;

  if (x_skip == 2) {
    for (int y = ae.y; y < y_end; y += y_skip) {
      const uint8_t *row = pix_ptr + y * stride;
      int x = ae.x;
      for (; x + 7 < x_end; x += 8) {
        uint64_t w;
        memcpy(&w, row + x, sizeof(w));
        h0[w & 0xff]++;
        h1[(w >> 16) & 0xff]++;
        h2[(w >> 32) & 0xff]++;
        h3[(w >> 48) & 0xff]++;
      }
      for (; x < x_end; x += 2) h0[row[x]]++;
    }
  } else {
    const int step4 = x_skip * 4;
    for (int y = ae.y; y < y_end; y += y_skip) {
      const uint8_t *row = pix_ptr + y * stride;
      int x = ae.x;
      for (; x + x_skip * 3 < x_end; x += step4) {
        h0[row[x]]++;
        h1[row[x + x_skip]]++;
        h2[row[x + x_skip * 2]]++;
        h3[row[x + x_skip * 3]]++;
      }
      for (; x < x_end; x += x_skip) h0[row[x]]++;
    }
  }

  for (int i = 0; i < 256; i++) h0[i] += h1[i] + h2[i] + h3[i];

  const uint32_t half = lum_total / 2;
  uint32_t lum_cur = 0;
  int lum_med = 0;
  for (int i = 255; i >= 0; i--) {
    lum_cur += h0[i];
    if (lum_cur >= half) {
      lum_med = i;
      break;
    }
  }
  return lum_med / 256.0f;
}

class AutoExposure {
public:
  int cam_num = 0;
  int exposure_time = 200;
  int exposure_time_max = 2262;
  float ev_scale = 150.0f;
  float min_ev = 2.0f;
  float max_ev = 10000.0f;
  bool dc_gain_enabled = false;
  int dc_gain_weight = DC_GAIN_MIN_WEIGHT;
  int gain_idx = ANALOG_GAIN_REC_IDX;
  float cur_ev[3] = {};
  float measured_grey_fraction = 0.0f;
  float target_grey_fraction = 0.125f;

  void init(int cam, int exp_max, float scale) {
    cam_num = cam;
    exposure_time = 200;
    exposure_time_max = exp_max;
    ev_scale = scale;
    min_ev = EXPOSURE_TIME_MIN * ANALOG_GAINS[ANALOG_GAIN_MIN_IDX];
    max_ev = exposure_time_max * DC_GAIN_FACTOR * ANALOG_GAINS[ANALOG_GAIN_MAX_IDX];
    dc_gain_weight = DC_GAIN_MIN_WEIGHT;
    gain_idx = ANALOG_GAIN_REC_IDX;
    cur_ev[0] = cur_ev[1] = cur_ev[2] = total_gain() * exposure_time;
  }

  float gain_factor() const {
    return 1.0f + dc_gain_weight * (DC_GAIN_FACTOR - 1.0f) / DC_GAIN_MAX_WEIGHT;
  }

  float total_gain() const { return ANALOG_GAINS[gain_idx] * gain_factor(); }

  float exposure_val_percent(uint32_t fid) const {
    float ev = cur_ev[fid % 3];
    return std::clamp((ev - min_ev) / (max_ev - min_ev), 0.0f, 1.0f) * 100.0f;
  }

  bool update(float grey_frac, uint32_t fid) {
    constexpr double target_mins[] = {0.1, 0.1, 0.125};
    const int old_t = exposure_time;
    const int old_g = gain_idx;
    const float grey = std::max(grey_frac, 1.0f / 256.0f);

    constexpr float dt = 0.05f;
    constexpr float k_grey = (dt / 10.0f) / (1.0f + dt / 10.0f);
    constexpr float k_ev = (dt / 0.05f) / (1.0f + dt / 0.05f);

    const float cur_ev_ = cur_ev[(fid - 1) % 3] * ev_scale;
    float new_target = static_cast<float>(std::clamp(
      0.4 - 0.3 * std::log2(1.0 + TARGET_GREY_FACTOR * cur_ev_) / std::log2(6000.0),
      target_mins[std::clamp(cam_num, 0, 2)], 0.4));
    float target_grey = (1.0f - k_grey) * target_grey_fraction + k_grey * new_target;

    float desired_ev = std::clamp(cur_ev_ / ev_scale * target_grey / grey, min_ev, max_ev);
    float k = (1.0f - k_ev) / 3.0f;
    desired_ev = k * cur_ev[0] + k * cur_ev[1] + k * cur_ev[2] + k_ev * desired_ev;

    bool enable_dc = dc_gain_enabled;
    if (!enable_dc && target_grey < DC_GAIN_ON_GREY) {
      enable_dc = true;
      dc_gain_weight = DC_GAIN_MIN_WEIGHT;
    } else if (enable_dc && target_grey > DC_GAIN_OFF_GREY) {
      enable_dc = false;
      dc_gain_weight = DC_GAIN_MAX_WEIGHT;
    }
    if (enable_dc && dc_gain_weight < DC_GAIN_MAX_WEIGHT) dc_gain_weight++;
    if (!enable_dc && dc_gain_weight > DC_GAIN_MIN_WEIGHT) dc_gain_weight--;

    float best_score = 1e9f;
    int best_g = gain_idx, best_t = exposure_time;
    const int min_g = std::max(gain_idx - 1, ANALOG_GAIN_MIN_IDX);
    const int max_g = std::min(gain_idx + 1, ANALOG_GAIN_MAX_IDX);
    for (int g = min_g; g <= max_g; g++) {
      float gain = ANALOG_GAINS[g] * gain_factor();
      int t = std::clamp(static_cast<int>(std::round(desired_ev / gain)), EXPOSURE_TIME_MIN, exposure_time_max);
      if (g < ANALOG_GAIN_REC_IDX && t > 20 && g < gain_idx) continue;
      float score = exposure_score(desired_ev, t, g, gain, gain_idx);
      if (score < best_score) {
        best_score = score;
        best_g = g;
        best_t = t;
      }
    }

    measured_grey_fraction = grey;
    target_grey_fraction = target_grey;
    gain_idx = best_g;
    exposure_time = best_t;
    dc_gain_enabled = enable_dc;
    cur_ev[fid % 3] = exposure_time * total_gain();
    return exposure_time != old_t || gain_idx != old_g;
  }
};

// ---- Media Controller & V4L2 camera device ----

using EntityMap = std::map<std::string, media_entity_desc>;

int open_entity(const EntityMap &entities, const char *name, int flags = O_RDWR) {
  auto it = entities.find(name);
  if (it == entities.end() || !it->second.dev.major) {
    errno = ENODEV;
    return -1;
  }
  const auto &dev = it->second.dev;
  return HANDLE_EINTR(open(util::string_format("/dev/char/%u:%u", dev.major, dev.minor).c_str(), flags | O_CLOEXEC));
}

bool set_media_link(int fd, const EntityMap &entities, const char *src, uint16_t pad, const char *sink, bool enable) {
  auto it_src = entities.find(src);
  auto it_sink = entities.find(sink);
  if (it_src == entities.end() || it_sink == entities.end()) return false;
  media_link_desc link = {};
  link.source.entity = it_src->second.id;
  link.source.index = pad;
  link.sink.entity = it_sink->second.id;
  link.sink.index = 0;
  link.flags = enable ? MEDIA_LNK_FL_ENABLED : 0;
  return ioctl(fd, MEDIA_IOC_SETUP_LINK, &link) == 0;
}

void reset_media_graph(int fd, EntityMap &entities) {
  entities.clear();
  media_entity_desc ent = {};
  for (ent.id = MEDIA_ENT_ID_FLAG_NEXT; ioctl(fd, MEDIA_IOC_ENUM_ENTITIES, &ent) == 0; ent.id |= MEDIA_ENT_ID_FLAG_NEXT) {
    entities[ent.name] = ent;
    if (strncmp(ent.name, "msm_csiphy", 10) && strncmp(ent.name, "msm_csid", 8)) continue;
    std::vector<media_link_desc> links(ent.links);
    media_links_enum desc = {};
    desc.entity = ent.id;
    desc.links = links.data();
    if (ioctl(fd, MEDIA_IOC_ENUM_LINKS, &desc) < 0) continue;
    for (auto &link : links) {
      if ((link.flags & (MEDIA_LNK_FL_ENABLED | MEDIA_LNK_FL_IMMUTABLE)) != MEDIA_LNK_FL_ENABLED) continue;
      link.flags &= ~MEDIA_LNK_FL_ENABLED;
      ioctl(fd, MEDIA_IOC_SETUP_LINK, &link);
    }
  }
}

bool set_subdev_fmt(int fd, uint32_t pad, uint32_t w, uint32_t h, uint32_t code) {
  v4l2_subdev_format fmt = {};
  fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
  fmt.pad = pad;
  fmt.format.width = w;
  fmt.format.height = h;
  fmt.format.code = code;
  fmt.format.field = V4L2_FIELD_NONE;
  if (ioctl(fd, VIDIOC_SUBDEV_S_FMT, &fmt) != 0) return false;
  return fmt.format.code == code && fmt.format.width == w && fmt.format.height == h;
}

struct ActiveCamera {
  const CameraRoute &route;
  bool enabled = false;
  bool streaming = false;
  bool zero_copy = false;
  bool links_enabled = false;

  int video_fd = -1;
  int sensor_fd = -1;

  int n_bufs = kVfeQueueDepth;
  int next_queue_idx = 0;
  std::vector<VisionBuf *> vipc_buffers;
  std::unique_ptr<VisionBuf[]> vfe_buffers;

  uint32_t stride = 0, uv_offset = 0, yuv_size = 0;
  uint32_t vipc_stride = 0, vipc_uv_offset = 0, vipc_yuv_size = 0;
  uint64_t readout_time_ns = 0;

  AutoExposure ae;
  Rect ae_rect = {};
  uint32_t frame_id = 0;
  bool publish = true;
  uint64_t last_frame_ns = 0;
  uint64_t last_capture_eof = 0;
  uint64_t last_capture_ts = 0;

  VisionIpcServer *vipc = nullptr;
  std::unique_ptr<PubMaster> pm;

  explicit ActiveCamera(const CameraRoute &r) : route(r), enabled(!getenv(r.disable_env)) {}
  ~ActiveCamera() { close_cam(nullptr); }

  void disable_links(const EntityMap *entities) {
    if (!links_enabled || !entities) return;
    int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC);
    if (mfd >= 0) {
      set_media_link(mfd, *entities, route.csid, ONE_PIX_CSID_SOURCE_PAD, route.vfe, false);
      set_media_link(mfd, *entities, route.csiphy, 1, route.csid, false);
      close(mfd);
    }
    links_enabled = false;
  }

  void close_cam(const EntityMap *entities) {
    if (video_fd >= 0) {
      if (streaming) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        ioctl(video_fd, VIDIOC_STREAMOFF, &type);
        streaming = false;
      }
      close(video_fd);
      video_fd = -1;
    }
    if (sensor_fd >= 0) {
      close(sensor_fd);
      sensor_fd = -1;
    }
    disable_links(entities);
    if (vfe_buffers) {
      for (int i = 0; i < n_bufs; i++) vfe_buffers[i].free();
      vfe_buffers.reset();
    }
    vipc_buffers.clear();
  }

  bool open_cam(const EntityMap &entities, VisionIpcServer *v) {
    if (!enabled) return false;
    vipc = v;

    auto lane_cfg = util::read_file(util::string_format(
        "/sys/bus/i2c/devices/%d-0036/of_node/port/endpoint/data-lanes", route.i2c_bus));
    if (lane_cfg.size() != static_cast<size_t>(route.lanes) * sizeof(uint32_t)) {
      LOGE("cam %d: expected %d CSI-2 lanes in DT", route.cam_num, route.lanes);
      enabled = false;
      return false;
    }

    if (!entities.count(route.csiphy) || !entities.count(route.csid) || !entities.count(route.vfe)) {
      LOGE("cam %d: CAMSS route unavailable", route.cam_num);
      enabled = false;
      return false;
    }

    video_fd = open_entity(entities, route.video, O_RDWR | O_NONBLOCK);
    sensor_fd = open_entity(entities, route.sensor, O_RDWR);
    if (video_fd < 0 || sensor_fd < 0) {
      LOGE("cam %d: failed to open video/sensor device: %s", route.cam_num, strerror(errno));
      close_cam(&entities);
      enabled = false;
      return false;
    }

    // Enable media links
    {
      int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC);
      bool ok = mfd >= 0 &&
                set_media_link(mfd, entities, route.csiphy, 1, route.csid, true) &&
                set_media_link(mfd, entities, route.csid, ONE_PIX_CSID_SOURCE_PAD, route.vfe, true);
      if (mfd >= 0) close(mfd);
      if (!ok) {
        LOGE("cam %d: failed to enable media links", route.cam_num);
        close_cam(&entities);
        enabled = false;
        return false;
      }
      links_enabled = true;
    }

    // Configure V4L2 subdev formats (RAW12 2688x1520 -> VFE PIX NV12 1344x760)
    bool fmt_ok = true;
    {
      int fd = open_entity(entities, route.csiphy);
      fmt_ok &= fd >= 0 && set_subdev_fmt(fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12) &&
                           set_subdev_fmt(fd, 1, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
      if (fd >= 0) close(fd);
    }
    {
      int fd = open_entity(entities, route.csid);
      fmt_ok &= fd >= 0 && set_subdev_fmt(fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12) &&
                           set_subdev_fmt(fd, ONE_PIX_CSID_SOURCE_PAD, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
      if (fd >= 0) close(fd);
    }
    fmt_ok &= set_subdev_fmt(sensor_fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
    {
      int fd = open_entity(entities, route.vfe);
      fmt_ok &= fd >= 0 && set_subdev_fmt(fd, 0, FRAME_WIDTH, FRAME_HEIGHT, MEDIA_BUS_FMT_SBGGR12_1X12);
      if (fmt_ok) {
        v4l2_subdev_selection sel = {};
        sel.which = V4L2_SUBDEV_FORMAT_ACTIVE;
        sel.pad = 0;
        sel.target = V4L2_SEL_TGT_COMPOSE;
        sel.r.width = OUT_WIDTH;
        sel.r.height = OUT_HEIGHT;
        fmt_ok &= (ioctl(fd, VIDIOC_SUBDEV_S_SELECTION, &sel) == 0);
        fmt_ok &= set_subdev_fmt(fd, 1, OUT_WIDTH, OUT_HEIGHT, MEDIA_BUS_FMT_YUYV8_1_5X8);
      }
      if (fd >= 0) close(fd);
    }

    auto [s, yh, _, sz] = get_nv12_info(OUT_WIDTH, OUT_HEIGHT);
    vipc_stride = stride = s;
    vipc_yuv_size = sz;
    vipc_uv_offset = s * yh;
    yuv_size = stride * OUT_HEIGHT * 3 / 2;

    v4l2_format vfmt = {};
    vfmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    vfmt.fmt.pix_mp.width = OUT_WIDTH;
    vfmt.fmt.pix_mp.height = OUT_HEIGHT;
    vfmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
    vfmt.fmt.pix_mp.num_planes = 1;
    vfmt.fmt.pix_mp.plane_fmt[0].bytesperline = stride;
    vfmt.fmt.pix_mp.plane_fmt[0].sizeimage = yuv_size;
    fmt_ok &= (ioctl(video_fd, VIDIOC_S_FMT, &vfmt) == 0) &&
              vfmt.fmt.pix_mp.pixelformat == V4L2_PIX_FMT_NV12 &&
              vfmt.fmt.pix_mp.num_planes == 1 &&
              vfmt.fmt.pix_mp.width == OUT_WIDTH &&
              vfmt.fmt.pix_mp.height == OUT_HEIGHT;
    if (!fmt_ok) {
      LOGE("cam %d: failed to configure V4L2 formats", route.cam_num);
      close_cam(&entities);
      enabled = false;
      return false;
    }
    stride = vfmt.fmt.pix_mp.plane_fmt[0].bytesperline;
    yuv_size = vfmt.fmt.pix_mp.plane_fmt[0].sizeimage;
    uv_offset = stride * OUT_HEIGHT;

    // Initialize AE and stage initial standard V4L2 controls (applied by os04c10 on STREAMON)
    const uint32_t init_vts = (route.driver ? OS04_DRIVER_VTS : OS04_20FPS_VTS) - (frame_sync_enabled() ? 4 : 0);
    const float ev_scale = route.driver ? 150.0f : 150.0f * 354.0f / 340.0f;
    ae.init(route.cam_num, static_cast<int>(init_vts - 8), ev_scale);
    readout_time_ns = route.driver ? 32934000ULL : 34234000ULL;
    const float fl_pix = route.focal_len / PIXEL_SIZE_MM / OUT_SCALE;
    ae_rect = get_exposure_rect(route.cam_num, fl_pix, OUT_WIDTH, OUT_HEIGHT);
    frame_id = route.stream_type == VISION_STREAM_WIDE_ROAD ? 1 : 0;

    PendingCtrls init_ctrls;
    init_ctrls.has_vts = true;
    init_ctrls.vts = init_vts;
    init_ctrls.has_exp = true;
    init_ctrls.exposure = ae.exposure_time;
    init_ctrls.gain_reg = ANALOG_GAINS_REG[ae.gain_idx];
    if (!apply_v4l2_ctrls(sensor_fd, init_ctrls)) {
      LOGE("cam %d: failed to stage initial V4L2 sensor controls: %s", route.cam_num, strerror(errno));
      close_cam(&entities);
      enabled = false;
      return false;
    }

    // Allocate VisionIPC DMABUF ring and attempt direct zero-copy capture
    v->create_buffers_with_sizes(route.stream_type, VIPC_BUFFER_COUNT,
                                 OUT_WIDTH, OUT_HEIGHT,
                                 vipc_yuv_size, vipc_stride, vipc_uv_offset);

    if (stride == vipc_stride && ioctl(video_fd, VFE_SET_UV_OFFSET, &vipc_uv_offset) == 0) {
      v4l2_requestbuffers req = {};
      req.count = VIPC_BUFFER_COUNT;
      req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      req.memory = V4L2_MEMORY_DMABUF;
      if (ioctl(video_fd, VIDIOC_REQBUFS, &req) == 0 && static_cast<int>(req.count) == VIPC_BUFFER_COUNT) {
        zero_copy = true;
        n_bufs = req.count;
        vipc_buffers.resize(n_bufs);
        for (int i = 0; i < n_bufs; i++) vipc_buffers[i] = v->get_buffer(route.stream_type, i);
      } else {
        v4l2_requestbuffers free_req = {};
        free_req.count = 0;
        free_req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        free_req.memory = V4L2_MEMORY_DMABUF;
        ioctl(video_fd, VIDIOC_REQBUFS, &free_req);
        uint32_t zero_uv = 0;
        ioctl(video_fd, VFE_SET_UV_OFFSET, &zero_uv);
      }
    }

    if (!zero_copy) {
      v4l2_requestbuffers req = {};
      req.count = kVfeQueueDepth;
      req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      req.memory = V4L2_MEMORY_DMABUF;
      if (ioctl(video_fd, VIDIOC_REQBUFS, &req) != 0) {
        LOGE("cam %d: REQBUFS failed: %s", route.cam_num, strerror(errno));
        close_cam(&entities);
        enabled = false;
        return false;
      }
      n_bufs = req.count;
      vfe_buffers = std::make_unique<VisionBuf[]>(n_bufs);
      for (int i = 0; i < n_bufs; i++) vfe_buffers[i].allocate(yuv_size);
    }

    pm = std::make_unique<PubMaster>(std::vector<const char *>{route.publish_name});
    LOG("cam %d: opened direct V4L2 (%ux%u stride=%u uv_off=%u zero_copy=%d)",
        route.cam_num, OUT_WIDTH, OUT_HEIGHT, vipc_stride, vipc_uv_offset, zero_copy);
    return true;
  }

  bool queue_frame(int idx) {
    v4l2_plane plane = {};
    if (zero_copy) {
      plane.m.fd = vipc_buffers[idx]->fd;
      plane.length = vipc_yuv_size;
    } else {
      plane.m.fd = vfe_buffers[idx].fd;
      plane.length = yuv_size;
    }
    v4l2_buffer buf = {};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = V4L2_MEMORY_DMABUF;
    buf.index = idx;
    buf.length = 1;
    buf.m.planes = &plane;
    return HANDLE_EINTR(ioctl(video_fd, VIDIOC_QBUF, &buf)) == 0;
  }

  void queue_all() {
    int count = zero_copy ? std::min(kVfeQueueDepth, n_bufs) : n_bufs;
    for (int i = 0; i < count; i++) queue_frame(i);
    next_queue_idx = count % n_bufs;
  }

  void queue_next(int dequeued) {
    if (zero_copy) {
      queue_frame(next_queue_idx);
      next_queue_idx = (next_queue_idx + 1) % n_bufs;
    } else {
      queue_frame(dequeued);
    }
  }

  // Apply 8 mm lens vignetting correction on the narrow road camera only.
  // All common OS04C10 ISP tables are already programmed by kernel vfe_pix_configure_isp().
  void apply_narrow_vignetting() {
    if (!route.vignetting) return;
    static const VfeRegWrite vregs[] = {
      {0x040, 0x00000d06},  // enable lens rolloff (bit 8)
      {0x6bc, 0x0b3c0000}, {0x6c0, 0x00670067}, {0x6c4, 0xd3b1300c}, {0x6c8, 0x13b1300c},
      {0x6d8, 0xec4e4000}, {0x6dc, 0x0100c003},
    };
    VfeWriteRegsCmd rcmd = {.regs = reinterpret_cast<uint64_t>(vregs), .count = std::size(vregs), .pad = 0};
    if (HANDLE_EINTR(ioctl(video_fd, VFE_WRITE_REGS, &rcmd)) != 0) {
      LOGW("cam %d: vignetting reg write failed: %s", route.cam_num, strerror(errno));
      return;
    }
    for (uint8_t bank : {14, 15}) {
      VfeDmiCmd dcmd = {};
      dcmd.dmi_cfg_offset = 0xc24;
      dcmd.ram_select = bank;
      dcmd.count = std::size(VIGNETTING_LUT);
      dcmd.data = reinterpret_cast<uint64_t>(VIGNETTING_LUT);
      if (HANDLE_EINTR(ioctl(video_fd, VFE_WRITE_DMI, &dcmd)) != 0) {
        LOGW("cam %d: vignetting DMI bank %u failed: %s", route.cam_num, bank, strerror(errno));
        return;
      }
    }
    HANDLE_EINTR(ioctl(video_fd, VFE_REG_UPDATE));
  }

  bool stream_on(const EntityMap &entities) {
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_STREAMON, &type)) != 0) {
      LOGE("cam %d: VIDIOC_STREAMON failed: %s", route.cam_num, strerror(errno));
      close_cam(&entities);
      enabled = false;
      return false;
    }
    streaming = true;
    apply_narrow_vignetting();
    return true;
  }

  int dequeue_frame(uint64_t *ts_out) {
    v4l2_plane plane = {};
    v4l2_buffer buf = {};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = V4L2_MEMORY_DMABUF;
    buf.length = 1;
    buf.m.planes = &plane;
    if (ioctl(video_fd, VIDIOC_DQBUF, &buf) != 0) return -errno;
    uint64_t ts = static_cast<uint64_t>(buf.timestamp.tv_sec) * 1000000000ULL +
                  static_cast<uint64_t>(buf.timestamp.tv_usec) * 1000ULL;
    if (last_capture_ts && (ts <= last_capture_ts || ts - last_capture_ts > 75000000ULL)) {
      LOGW("cam %d: capture gap %.2f ms seq=%u", route.cam_num,
           static_cast<int64_t>(ts - last_capture_ts) / 1e6, buf.sequence);
    }
    last_capture_ts = ts;
    *ts_out = ts;
    return static_cast<int>(buf.index);
  }

  void send_cereal_and_vipc(VisionBuf *vbuf, uint32_t fid, uint64_t sof, uint64_t eof) {
    VisionIpcBufExtra extra = {};
    extra.frame_id = fid;
    extra.timestamp_sof = sof;
    extra.timestamp_eof = eof;
    vbuf->set_frame_id(fid);
    vipc->send(vbuf, &extra, false);

    MessageBuilder msg;
    auto framed = (msg.initEvent().*(route.init_state))();
    framed.setFrameId(fid);
    framed.setRequestId(fid);
    framed.setTimestampEof(eof);
    framed.setTimestampSof(sof);
    framed.setIntegLines(ae.exposure_time);
    framed.setGain(ae.total_gain());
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
    {
      int mfd = open("/dev/media0", O_RDWR | O_CLOEXEC);
      if (mfd < 0) {
        LOGE("failed to open /dev/media0: %s", strerror(errno));
        util::sleep_for(500);
        continue;
      }
      reset_media_graph(mfd, entities);
      close(mfd);
    }

    VisionIpcServer v("camerad");
    std::vector<std::unique_ptr<ActiveCamera>> cams;
    for (const auto &route : ROUTES) {
      auto cam = std::make_unique<ActiveCamera>(route);
      if (cam->open_cam(entities, &v)) {
        cams.push_back(std::move(cam));
      }
    }

    if (cams.empty()) {
      LOGE("no cameras available; retrying");
      util::sleep_for(1000);
      continue;
    }

    for (auto &cam : cams) cam->queue_all();

    // Start in reverse order (driver -> road -> wide) with 10 ms stagger
    // (each os04c10 STREAMON also spends ~28 ms on I2C init -> ~38 ms total stagger).
    for (int i = static_cast<int>(cams.size()) - 1; i >= 0; i--) {
      cams[i]->stream_on(entities);
      if (i > 0) util::sleep_for(10);
    }
    cams.erase(std::remove_if(cams.begin(), cams.end(), [](const auto &c) { return !c->streaming; }), cams.end());
    if (cams.empty()) {
      LOGE("all cameras failed STREAMON; retrying");
      util::sleep_for(1000);
      continue;
    }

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
      cams[road_pos]->publish = false;
      cams[wide_pos]->publish = false;
      if (driver_pos >= 0) cams[driver_pos]->publish = false;
      LOGW("frame clock lock enabled");
    }

    int driver_held = 0;
    bool pair_started = false;
    uint32_t pair_first_id = 0;

    const uint64_t start_ns = nanos_since_boot();
    for (auto &cam : cams) cam->last_frame_ns = start_ns;

    std::vector<pollfd> pfds(cams.size());
    for (size_t i = 0; i < cams.size(); i++) {
      pfds[i] = {cams[i]->video_fd, POLLIN, 0};
    }

    struct ReadyFrame {
      size_t cam_idx;
      int buf_idx;
      uint64_t sof;
      uint64_t eof;
      bool published;
    };
    std::vector<ReadyFrame> ready;
    std::vector<PendingCtrls> deferred(cams.size());
    bool need_restart = false;

    while (!do_exit && !need_restart) {
      int pr = poll(pfds.data(), pfds.size(), 200);
      if (pr < 0) continue;

      const uint64_t poll_now = nanos_since_boot();
      bool has_deferred = false;

      for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
          if (!has_deferred) break;
          if (poll(pfds.data(), pfds.size(), 0) <= 0) break;
        }
        ready.clear();

        // Phase 1: dequeue, phase lock, cache sync, and zero-copy publish
        for (size_t i = 0; i < cams.size(); i++) {
          auto &cam = *cams[i];
          if (pass == 0 && poll_now - cam.last_frame_ns >= CAMERA_RECONNECT_TIMEOUT_NS) {
            LOGE("cam %d stalled 30s; restarting pipeline", cam.route.cam_num);
            need_restart = true;
            break;
          }
          if (!(pfds[i].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) continue;

          uint64_t ts = 0;
          int buf_idx = (pfds[i].revents & POLLIN) ? cam.dequeue_frame(&ts) : -EIO;
          if (buf_idx < 0) {
            if (buf_idx != -EAGAIN && buf_idx != -ETIMEDOUT) util::sleep_for(1);
            continue;
          }

          const uint64_t now_boot = nanos_since_boot();
          cam.last_frame_ns = now_boot;
          const int64_t sof_raw_ns = monotonic_raw_ns() - static_cast<int64_t>(now_boot - ts) -
                                     static_cast<int64_t>(cam.readout_time_ns);

          const int lock_idx = (static_cast<int>(i) == road_pos) ? FrameSync::ROAD :
                               (static_cast<int>(i) == wide_pos) ? FrameSync::WIDE : -1;
          bool publish_after = false;

          if (lock_idx >= 0 && sync.enabled) {
            bool had_vts = deferred[i].has_vts;
            sync.on_frame(lock_idx, sof_raw_ns, deferred[i]);
            if (deferred[i].has_vts && !had_vts) deferred[i].lock_tag = lock_idx;

            if (!pair_started && !sync.acquiring()) {
              const int other_pos = (lock_idx == FrameSync::ROAD) ? wide_pos : road_pos;
              const uint64_t other_eof = cams[other_pos]->last_capture_eof;
              const bool other_delivered = std::llabs(static_cast<int64_t>(ts) - static_cast<int64_t>(other_eof)) < FrameClock::PERIOD_NS / 2;
              uint32_t pair_id = other_delivered ? cams[other_pos]->frame_id : (cam.frame_id + 1);
              if (driver_pos >= 0 && cams[driver_pos]->last_capture_eof != 0) {
                const int64_t lag = FrameClock::PERIOD_NS / 2 +
                                    static_cast<int64_t>(cams[driver_pos]->readout_time_ns) -
                                    static_cast<int64_t>(cam.readout_time_ns);
                const int64_t since_drv = static_cast<int64_t>(ts) - static_cast<int64_t>(cams[driver_pos]->last_capture_eof);
                pair_id = cams[driver_pos]->frame_id + static_cast<uint32_t>(static_cast<int32_t>(
                    std::lround(static_cast<double>(since_drv + lag) / FrameClock::PERIOD_NS)));
              }
              cam.frame_id = pair_id - 1;
              if (other_delivered) {
                cams[other_pos]->frame_id = pair_id;
                publish_after = true;
              } else {
                cams[other_pos]->frame_id = pair_id - 1;
                cams[road_pos]->publish = true;
                cams[wide_pos]->publish = true;
              }
              pair_started = true;
              pair_first_id = pair_id + (publish_after ? 1 : 0);
              LOGW("frame clock publishing road/wide from frame %u", pair_first_id);
            }
          } else if (static_cast<int>(i) == driver_pos && sync.enabled) {
            bool had_vts = deferred[i].has_vts;
            const int64_t phase = sync.on_driver_frame(sof_raw_ns, deferred[i]);
            if (deferred[i].has_vts && !had_vts) deferred[i].lock_tag = 2;

            if (!cam.publish) {
              const bool drv_ready = sync.driver.locked && pair_started && cam.frame_id + 1 >= pair_first_id;
              driver_held++;
              if (drv_ready || sync.driver.failed || driver_held >= 2 * FrameSync::ACQUIRE_TIMEOUT_FRAMES) {
                cam.publish = true;
                if (drv_ready) LOGW("driver locked; publishing from frame %u", cam.frame_id + 1);
                else LOGW("driver unlocked (phase %.3f ms); publishing", phase / 1e6);
              }
            }
          }

          if (sync.enabled && cam.publish && cam.last_capture_eof != 0) {
            int64_t periods = static_cast<int64_t>(std::lround(
                static_cast<double>(static_cast<int64_t>(ts) - static_cast<int64_t>(cam.last_capture_eof)) / FrameClock::PERIOD_NS));
            if (periods > 1 && periods < 100) {
              cam.frame_id += static_cast<uint32_t>(periods - 1);
              LOGW("cam %d lost %lld frame(s)", cam.route.cam_num, static_cast<long long>(periods - 1));
            }
          }
          cam.last_capture_eof = ts;
          const bool was_published = cam.publish;
          const uint32_t fid = ++cam.frame_id;
          const uint64_t sof = ts > cam.readout_time_ns ? ts - cam.readout_time_ns : 0;

          if (cam.zero_copy) {
            VisionBuf *vbuf = cam.vipc_buffers[buf_idx];
            vbuf->sync(VISIONBUF_SYNC_FROM_DEVICE);
            if (was_published) {
              cam.send_cereal_and_vipc(vbuf, fid, sof, ts);
            }
          } else {
            cam.vfe_buffers[buf_idx].sync(VISIONBUF_SYNC_FROM_DEVICE);
          }

          if (publish_after) {
            cams[road_pos]->publish = true;
            cams[wide_pos]->publish = true;
          }
          ready.push_back({i, buf_idx, sof, ts, was_published});
        }

        if (need_restart) break;

        // Phase 2: AE histogram, fallback copy (if non-zero-copy), and QBUF requeue
        for (const auto &rf : ready) {
          auto &cam = *cams[rf.cam_idx];
          const uint8_t *nv12 = cam.zero_copy ? static_cast<const uint8_t *>(cam.vipc_buffers[rf.buf_idx]->addr)
                                              : static_cast<const uint8_t *>(cam.vfe_buffers[rf.buf_idx].addr);
          const int y_skip = cam.route.driver ? 4 : 2;
          const float grey = calculate_exposure_value_fast(nv12, static_cast<int>(cam.stride), cam.ae_rect, 2, y_skip);
          if (cam.ae.update(grey, cam.frame_id)) {
            deferred[rf.cam_idx].has_exp = true;
            deferred[rf.cam_idx].exposure = cam.ae.exposure_time;
            deferred[rf.cam_idx].gain_reg = ANALOG_GAINS_REG[cam.ae.gain_idx];
          }

          if (rf.published && !cam.zero_copy) {
            VisionBuf *vbuf = v.get_buffer(cam.route.stream_type);
            const uint8_t *src = nv12;
            uint8_t *dst = static_cast<uint8_t *>(vbuf->addr);
            if (cam.stride == cam.vipc_stride) {
              memcpy(dst, src, cam.stride * OUT_HEIGHT);
              memcpy(dst + cam.vipc_uv_offset, src + cam.uv_offset, cam.stride * OUT_HEIGHT / 2);
            } else {
              for (uint32_t y = 0; y < OUT_HEIGHT; y++) {
                memcpy(dst + y * cam.vipc_stride, src + y * cam.stride, OUT_WIDTH);
              }
              for (uint32_t y = 0; y < OUT_HEIGHT / 2; y++) {
                memcpy(dst + cam.vipc_uv_offset + y * cam.vipc_stride, src + cam.uv_offset + y * cam.stride, OUT_WIDTH);
              }
            }
            vbuf->sync(VISIONBUF_SYNC_TO_DEVICE);
            cam.send_cereal_and_vipc(vbuf, cam.frame_id, rf.sof, rf.eof);
          }

          cam.queue_next(rf.buf_idx);
          has_deferred |= !deferred[rf.cam_idx].empty();
        }
      }

      // Phase 3: flush deferred V4L2 controls (VBLANK + EXPOSURE + ANALOGUE_GAIN) after frame delivery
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
