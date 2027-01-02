// Thin camerad client for VamOS `camd` (`/run/vamos/camd.sock`).
// Receives zero-copy DMA-BUF FDs once via SCM_RIGHTS, imports them directly into
// VisionIpcServer, and forwards 20 Hz frame events to VisionIPC and cereal.

#include "system/camerad/cameras/camera_common.h"

#include <poll.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "common/hardware/asius/vamos_ipc.h"
#include "common/swaglog.h"
#include "common/util.h"
#include "msgq/visionipc/visionipc_server.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "openpilot/cereal/visionstream.h"

namespace {

constexpr const char *CAMD_SOCK = "/run/vamos/camd.sock";
constexpr uint16_t OP_SUBSCRIBE = 0x0001;
constexpr uint16_t OP_STREAM_INFO = 0x0010;
constexpr uint16_t OP_READY = 0x0011;
constexpr uint16_t OP_FRAME = 0x0012;

struct StreamInfo {
  uint32_t cam_num, n_bufs, width, height, stride, uv_offset, yuv_size, mmap_len;
};
static_assert(sizeof(StreamInfo) == 32);

struct FrameEvent {
  uint64_t timestamp_sof, timestamp_eof;
  uint32_t frame_id, cam_num, buf_idx, integ_lines;
  float gain, measured_grey, target_grey, exposure_val_pct;
  uint8_t high_conv_gain, pad[7];
};
static_assert(sizeof(FrameEvent) == 56);

struct CamMapping {
  VisionStreamType stream_type;
  const char *publish_name;
  cereal::FrameData::Builder (cereal::Event::Builder::*init_state)();
};

constexpr CamMapping CAM_MAP[3] = {
  {VISION_STREAM_WIDE_ROAD, "wideRoadCameraState", &cereal::Event::Builder::initWideRoadCameraState},
  {VISION_STREAM_NARROW_ROAD, "narrowRoadCameraState", &cereal::Event::Builder::initNarrowRoadCameraState},
  {VISION_STREAM_CABIN, "cabinCameraState", &cereal::Event::Builder::initCabinCameraState},
};

// Returns 1 when readable, 0 on timeout/EINTR, -1 on error/hangup.
int wait_readable(int sock) {
  struct pollfd pfd = {sock, POLLIN, 0};
  int pr = poll(&pfd, 1, 200);
  if (pr < 0) return errno == EINTR ? 0 : -1;
  if (pr == 0) return 0;
  return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) ? -1 : 1;
}

}  // namespace

void camerad_thread() {
  LOG("-- vamos camerad client starting");
  ExitHandler do_exit;

  int sock = -1;
  while (!do_exit && (sock = vamos_ipc::connect_unix(CAMD_SOCK)) < 0) {
    LOGW("waiting for %s (%s)", CAMD_SOCK, strerror(errno));
    util::sleep_for(200);
  }
  if (sock < 0) return;

  uint32_t cam_mask = 0x7u;
  if (!vamos_ipc::send_frame(sock, OP_SUBSCRIBE, &cam_mask, sizeof(cam_mask))) {
    LOGE("failed to subscribe to camd");
    close(sock);
    return;
  }

  VisionIpcServer v("camerad");
  std::unique_ptr<PubMaster> pms[3];
  uint32_t cam_nbufs[3] = {0, 0, 0};
  std::vector<uint8_t> payload;

  // Phase 1: Receive OP_STREAM_INFO + DMA-BUF FDs until OP_READY.
  while (!do_exit) {
    int ready = wait_readable(sock);
    if (ready == 0) continue;
    if (ready < 0) {
      close(sock);
      return;
    }

    vamos_ipc::FrameHdr hdr = {};
    std::vector<int> fds;
    if (!vamos_ipc::recv_exact_with_fds(sock, &hdr, sizeof(hdr), fds)) {
      LOGE("camd disconnected during setup");
      close(sock);
      return;
    }
    payload.resize(hdr.len);
    if (hdr.len > 0 && !vamos_ipc::recv_exact_with_fds(sock, payload.data(), hdr.len, fds)) {
      for (int f : fds) close(f);
      LOGE("camd truncated payload during setup");
      close(sock);
      return;
    }

    if (hdr.opcode == OP_STREAM_INFO && payload.size() == sizeof(StreamInfo)) {
      StreamInfo info = {};
      memcpy(&info, payload.data(), sizeof(info));
      if (info.cam_num < 3 && fds.size() == info.n_bufs) {
        const auto &m = CAM_MAP[info.cam_num];
        v.import_buffers_with_sizes(m.stream_type, fds, info.width, info.height,
                                    info.yuv_size, info.stride, info.uv_offset);
        pms[info.cam_num] = std::make_unique<PubMaster>(std::vector<const char *>{m.publish_name});
        cam_nbufs[info.cam_num] = info.n_bufs;
        LOG("camd stream cam=%u %ux%u stride=%u uv=%u bufs=%u",
            info.cam_num, info.width, info.height, info.stride, info.uv_offset, info.n_bufs);
        continue;
      }
    }
    for (int f : fds) close(f);
    if (hdr.opcode == OP_READY) break;
  }

  if (do_exit) {
    close(sock);
    return;
  }

  v.start_listener();
  LOG("-- vamos camerad streaming");

  // Phase 2: Fast zero-copy 20 Hz frame relay (no per-frame SCM_RIGHTS / heap allocs).
  while (!do_exit) {
    int ready = wait_readable(sock);
    if (ready == 0) continue;
    if (ready < 0) break;

    vamos_ipc::FrameHdr hdr = {};
    if (!vamos_ipc::recv_exact(sock, &hdr, sizeof(hdr))) break;
    if (hdr.opcode == OP_FRAME && hdr.len == sizeof(FrameEvent)) {
      FrameEvent ev = {};
      if (!vamos_ipc::recv_exact(sock, &ev, sizeof(ev))) break;
      if (ev.cam_num >= 3 || ev.buf_idx >= cam_nbufs[ev.cam_num]) continue;

      const auto &m = CAM_MAP[ev.cam_num];
      VisionIpcBufExtra extra = {ev.frame_id, ev.timestamp_sof, ev.timestamp_eof};
      // camd already synced DMA-BUF from device and flushed trailing frame_id.
      v.send(v.get_buffer(m.stream_type, static_cast<int>(ev.buf_idx)), &extra, false);

      MessageBuilder msg;
      auto framed = (msg.initEvent().*(m.init_state))();
      framed.setFrameId(ev.frame_id);
      framed.setRequestId(ev.frame_id);
      framed.setTimestampEof(ev.timestamp_eof);
      framed.setTimestampSof(ev.timestamp_sof);
      framed.setIntegLines(ev.integ_lines);
      framed.setGain(ev.gain);
      framed.setHighConversionGain(ev.high_conv_gain != 0);
      framed.setSensor(cereal::FrameData::ImageSensor::OS04C10);
      framed.setMeasuredGreyFraction(ev.measured_grey);
      framed.setTargetGreyFraction(ev.target_grey);
      framed.setExposureValPercent(ev.exposure_val_pct);
      pms[ev.cam_num]->send(m.publish_name, msg);
    } else if (hdr.len > 0) {
      payload.resize(hdr.len);
      if (!vamos_ipc::recv_exact(sock, payload.data(), hdr.len)) break;
    }
  }

  close(sock);
  LOG("-- vamos camerad stopping");
}
