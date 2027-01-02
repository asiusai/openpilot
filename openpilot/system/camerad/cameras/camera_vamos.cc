// Thin camerad client for VamOS `camd` (`/run/vamos/camd.sock`).
// Receives zero-copy DMA-BUF FDs once via SCM_RIGHTS, imports them directly into
// VisionIpcServer, and forwards 20 Hz frame events to VisionIPC and cereal.

#include "system/camerad/cameras/camera_common.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "common/swaglog.h"
#include "common/timing.h"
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

struct __attribute__((packed)) FrameHdr {
  uint32_t len;
  uint16_t opcode;
  uint16_t flags;
};
static_assert(sizeof(FrameHdr) == 8);

struct StreamInfo {
  uint32_t cam_num;
  uint32_t n_bufs;
  uint32_t width;
  uint32_t height;
  uint32_t stride;
  uint32_t uv_offset;
  uint32_t yuv_size;
  uint32_t mmap_len;
};
static_assert(sizeof(StreamInfo) == 32);

struct FrameEvent {
  uint64_t timestamp_sof;
  uint64_t timestamp_eof;
  uint32_t frame_id;
  uint32_t cam_num;
  uint32_t buf_idx;
  uint32_t integ_lines;
  float gain;
  float measured_grey;
  float target_grey;
  float exposure_val_pct;
  uint8_t high_conv_gain;
  uint8_t pad[7];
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

bool write_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
    if (n > 0) {
      off += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

bool recv_exact_with_fds(int fd, void *buf, size_t len, std::vector<int> &fds_out) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t off = 0;
  char cmsg_buf[CMSG_SPACE(sizeof(int) * 32)];
  while (off < len) {
    struct iovec iov = {p + off, len - off};
    struct msghdr msg = {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);
    ssize_t n = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
      if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        const int *rfds = reinterpret_cast<const int *>(CMSG_DATA(cmsg));
        for (size_t i = 0; i < count; ++i) {
          fds_out.push_back(rfds[i]);
        }
      }
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool recv_exact(int fd, void *buf, size_t len) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, p + off, len - off, 0);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

int connect_camd() {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return -1;
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, CAMD_SOCK, sizeof(addr.sun_path) - 1);
  if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

}  // namespace

void camerad_thread() {
  LOG("-- vamos camerad client starting");
  ExitHandler do_exit;

  int sock = -1;
  while (!do_exit && (sock = connect_camd()) < 0) {
    LOGW("waiting for %s (%s)", CAMD_SOCK, strerror(errno));
    util::sleep_for(200);
  }
  if (sock < 0) return;

  uint32_t cam_mask = 0x7u;
  FrameHdr sub = {sizeof(cam_mask), OP_SUBSCRIBE, 0};
  if (!write_all(sock, &sub, sizeof(sub)) || !write_all(sock, &cam_mask, sizeof(cam_mask))) {
    LOGE("failed to subscribe to camd");
    close(sock);
    return;
  }

  VisionIpcServer v("camerad");
  std::unique_ptr<PubMaster> pms[3];
  bool cam_active[3] = {false, false, false};
  uint32_t cam_nbufs[3] = {0, 0, 0};

  // Phase 1: Receive OP_STREAM_INFO + DMA-BUF FDs until OP_READY
  std::vector<uint8_t> payload;
  while (!do_exit) {
    struct pollfd pfd = {sock, POLLIN, 0};
    int pr = poll(&pfd, 1, 200);
    if (pr == 0) continue;
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }

    FrameHdr hdr = {};
    std::vector<int> fds;
    if (!recv_exact_with_fds(sock, &hdr, sizeof(hdr), fds)) {
      LOGE("camd disconnected during setup");
      close(sock);
      return;
    }
    payload.resize(hdr.len);
    if (hdr.len > 0 && !recv_exact_with_fds(sock, payload.data(), hdr.len, fds)) {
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
        cam_active[info.cam_num] = true;
        cam_nbufs[info.cam_num] = info.n_bufs;
        LOG("camd stream cam=%u %ux%u stride=%u uv=%u bufs=%u",
            info.cam_num, info.width, info.height, info.stride, info.uv_offset, info.n_bufs);
      } else {
        for (int f : fds) close(f);
      }
    } else {
      for (int f : fds) close(f);
      if (hdr.opcode == OP_READY) {
        break;
      }
    }
  }

  if (do_exit) {
    close(sock);
    return;
  }

  v.start_listener();
  LOG("-- vamos camerad streaming");

  // Phase 2: Fast zero-copy 20 Hz frame relay (no per-frame SCM_RIGHTS / heap allocs)
  while (!do_exit) {
    struct pollfd pfd = {sock, POLLIN, 0};
    int pr = poll(&pfd, 1, 200);
    if (pr == 0) continue;
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
      LOGE("camd socket closed");
      break;
    }

    FrameHdr hdr = {};
    if (!recv_exact(sock, &hdr, sizeof(hdr))) break;
    if (hdr.opcode == OP_FRAME && hdr.len == sizeof(FrameEvent)) {
      FrameEvent ev = {};
      if (!recv_exact(sock, &ev, sizeof(ev))) break;
      if (ev.cam_num >= 3 || !cam_active[ev.cam_num] || ev.buf_idx >= cam_nbufs[ev.cam_num]) {
        continue;
      }
      const auto &m = CAM_MAP[ev.cam_num];
      VisionBuf *buf = v.get_buffer(m.stream_type, static_cast<int>(ev.buf_idx));
      VisionIpcBufExtra extra = {ev.frame_id, ev.timestamp_sof, ev.timestamp_eof};
      // camd already synced DMA-BUF from device and flushed trailing frame_id.
      v.send(buf, &extra, false);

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
      if (!recv_exact(sock, payload.data(), hdr.len)) break;
    }
  }

  close(sock);
  LOG("-- vamos camerad stopping");
}
