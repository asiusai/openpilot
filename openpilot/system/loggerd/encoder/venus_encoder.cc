#include "system/loggerd/encoder/venus_encoder.h"

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/swaglog.h"
#include "common/util.h"

namespace {

// Match or exceed VIPC_BUFFER_COUNT (18) so each VisionIPC DMABUF stays bound
// to one V4L2 slot and vb2 reuses its SMMU attachment without remapping.
constexpr unsigned int kInputBufferCount = 24;
constexpr unsigned int kCaptureBufferCount = 8;

bool ioctl_ok(int fd, unsigned long req, void *arg, const char *name) {
  if (HANDLE_EINTR(ioctl(fd, req, arg)) < 0) {
    LOGE("Venus encoder %s failed: %d (%s)", name, errno, strerror(errno));
    return false;
  }
  return true;
}

v4l2_buffer venus_buffer(v4l2_buf_type type, v4l2_plane &plane, uint32_t index = 0) {
  v4l2_buffer b = {};
  b.index = index;
  b.type = type;
  b.memory = type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ? V4L2_MEMORY_MMAP : V4L2_MEMORY_DMABUF;
  b.m.planes = &plane;
  b.length = 1;
  return b;
}

bool try_dequeue(int fd, v4l2_buffer &buf) {
  if (ioctl(fd, VIDIOC_DQBUF, &buf) == 0) return true;
  if (errno != EAGAIN && errno != EINTR) LOGE("Venus encoder DQBUF type %u failed: %s", buf.type, strerror(errno));
  return false;
}

bool sync_dma_buffer(int fd, uint64_t flags) {
  struct dma_buf_sync s = {.flags = flags};
  return HANDLE_EINTR(ioctl(fd, DMA_BUF_IOCTL_SYNC, &s)) == 0 || errno == ENOTTY;
}

template <typename F>
size_t find_nal(const capnp::byte *data, size_t size, bool hevc, F match) {
  for (size_t i = 0; i + 4 < size; ) {
    size_t sc = (data[i] == 0 && data[i + 1] == 0) ? (data[i + 2] == 1 ? 3 : (data[i + 2] == 0 && data[i + 3] == 1 ? 4 : 0)) : 0;
    if (!sc) { ++i; continue; }
    const uint8_t nal = hevc ? (data[i + sc] >> 1) & 0x3f : data[i + sc] & 0x1f;
    if (match(i, nal)) return i;
    i += sc + 1;
  }
  return size;
}

std::vector<capnp::byte> extract_codec_header(const capnp::byte *data, size_t size, bool hevc) {
  size_t end = find_nal(data, size, hevc, [&](size_t i, uint8_t t) { return i > 0 && (hevc ? t <= 31 : (t >= 1 && t <= 5)); });
  return end < size ? std::vector<capnp::byte>(data, data + end) : std::vector<capnp::byte>{};
}

bool bitstream_is_keyframe(const capnp::byte *data, size_t size, bool hevc) {
  bool is_key = false;
  find_nal(data, size, hevc, [&](size_t, uint8_t t) {
    if (hevc ? (t >= 19 && t <= 21) : t == 5) { is_key = true; return true; }
    return hevc ? t <= 31 : (t >= 1 && t <= 5);
  });
  return is_key;
}

int try_open_venus(const std::string &path) {
  int fd = HANDLE_EINTR(open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC));
  if (fd < 0) return -1;
  v4l2_capability cap = {};
  if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0 &&
      strcmp(reinterpret_cast<const char *>(cap.driver), "qcom-venus") == 0 &&
      strstr(reinterpret_cast<const char *>(cap.card), "encoder") != nullptr) {
    return fd;
  }
  close(fd);
  return -1;
}

int open_venus_encoder() {
  static std::mutex lock;
  static std::string cached;
  {
    std::scoped_lock lk(lock);
    if (!cached.empty()) { if (int fd = try_open_venus(cached); fd >= 0) return fd; }
  }
  for (int i = 0; i < 64; ++i) {
    std::string cand = util::string_format("/dev/video%d", i);
    if (int fd = try_open_venus(cand); fd >= 0) {
      std::scoped_lock lk(lock);
      cached = cand;
      return fd;
    }
  }
  return -1;
}

}  // namespace

VenusEncoder::VenusEncoder(const EncoderInfo &encoder_info, int in_width, int in_height)
    : VideoEncoder(encoder_info, in_width, in_height) {
  out_width = std::min(out_width, in_width);
  out_height = std::min(out_height, in_height);
  valid = initialize();
  if (!valid) {
    cleanup();
    LOGE("Venus encoder init failed for %s", encoder_info.publish_name);
  }
}

VenusEncoder::~VenusEncoder() {
  encoder_close();
  cleanup();
}

bool VenusEncoder::set_control(uint32_t id, int32_t value, bool required) {
  v4l2_control c = {.id = id, .value = value};
  if (ioctl(fd, VIDIOC_S_CTRL, &c) == 0) return true;
  if (required) LOGE("Venus control 0x%x=%d failed: %s", id, value, strerror(errno));
  return !required;
}

bool VenusEncoder::initialize() {
  fd = open_venus_encoder();
  if (fd < 0) { LOGE("Qualcomm Venus encoder device not found"); return false; }
  wakeup_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (wakeup_fd < 0) return false;

  const EncoderSettings s = encoder_info.get_settings(in_width);
  hevc = s.encode_type == cereal::EncodeIndex::Type::FULL_H_E_V_C;
  constant_bitrate = s.constant_bitrate;
  current_bitrate = s.bitrate;

  v4l2_format in_fmt = {.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE};
  in_fmt.fmt.pix_mp = {.width = static_cast<uint32_t>(in_width), .height = static_cast<uint32_t>(in_height),
                       .pixelformat = V4L2_PIX_FMT_NV12, .field = V4L2_FIELD_NONE, .colorspace = V4L2_COLORSPACE_REC709};
  v4l2_format cap_fmt = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};
  cap_fmt.fmt.pix_mp = {.width = static_cast<uint32_t>(out_width), .height = static_cast<uint32_t>(out_height),
                        .pixelformat = hevc ? V4L2_PIX_FMT_HEVC : V4L2_PIX_FMT_H264, .field = V4L2_FIELD_NONE};
  v4l2_selection crop = {.type = V4L2_BUF_TYPE_VIDEO_OUTPUT, .target = V4L2_SEL_TGT_CROP,
                         .r = {0, 0, static_cast<uint32_t>(in_width), static_cast<uint32_t>(in_height)}};
  v4l2_streamparm sp = {.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE};
  sp.parm.output.timeperframe = {1, static_cast<uint32_t>(encoder_info.fps)};

  if (!ioctl_ok(fd, VIDIOC_S_FMT, &in_fmt, "S_FMT in") || !ioctl_ok(fd, VIDIOC_S_FMT, &cap_fmt, "S_FMT cap") ||
      !ioctl_ok(fd, VIDIOC_S_SELECTION, &crop, "S_SELECTION") || !ioctl_ok(fd, VIDIOC_S_PARM, &sp, "S_PARM")) {
    return false;
  }

  input_size = in_fmt.fmt.pix_mp.plane_fmt[0].sizeimage;
  input_stride = in_fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
  input_uv_offset = input_stride * in_fmt.fmt.pix_mp.height;
  if (cap_fmt.fmt.pix_mp.num_planes != 1 || in_fmt.fmt.pix_mp.num_planes != 1 ||
      cap_fmt.fmt.pix_mp.plane_fmt[0].sizeimage == 0 || input_size < input_uv_offset + input_stride * ((in_height + 1) / 2)) {
    LOGE("Venus encoder returned invalid buffer geometry");
    return false;
  }

  if (!set_control(V4L2_CID_MPEG_VIDEO_BITRATE_MODE, constant_bitrate ? V4L2_MPEG_VIDEO_BITRATE_MODE_CBR : V4L2_MPEG_VIDEO_BITRATE_MODE_VBR) ||
      !set_control(V4L2_CID_MPEG_VIDEO_BITRATE, s.bitrate) || !set_control(V4L2_CID_MPEG_VIDEO_GOP_SIZE, s.gop_size) ||
      !set_control(V4L2_CID_MPEG_VIDEO_B_FRAMES, s.b_frames) ||
      !set_control(V4L2_CID_MPEG_VIDEO_HEADER_MODE, V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME)) {
    return false;
  }
  set_control(V4L2_CID_MPEG_VIDEO_BITRATE_PEAK, s.bitrate, false);
  if (hevc) {
    if (!set_control(V4L2_CID_MPEG_VIDEO_HEVC_PROFILE, V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN) ||
        !set_control(V4L2_CID_MPEG_VIDEO_HEVC_LEVEL, V4L2_MPEG_VIDEO_HEVC_LEVEL_4) ||
        !set_control(V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP, 51)) return false;
  } else {
    set_control(V4L2_CID_MPEG_VIDEO_H264_PROFILE, V4L2_MPEG_VIDEO_H264_PROFILE_CONSTRAINED_BASELINE, false);
    set_control(V4L2_CID_MPEG_VIDEO_H264_LEVEL, V4L2_MPEG_VIDEO_H264_LEVEL_3_2, false);
    set_control(V4L2_CID_MPEG_VIDEO_H264_LOOP_FILTER_MODE, V4L2_MPEG_VIDEO_H264_LOOP_FILTER_MODE_ENABLED, false);
    if (!set_control(V4L2_CID_MPEG_VIDEO_H264_I_PERIOD, 1)) return false;
  }

  v4l2_requestbuffers cap_req = {.count = kCaptureBufferCount, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_MMAP};
  if (!ioctl_ok(fd, VIDIOC_REQBUFS, &cap_req, "REQBUFS cap") || cap_req.count == 0) return false;
  capture_buffers.resize(cap_req.count);
  for (unsigned int i = 0; i < capture_buffers.size(); ++i) {
    v4l2_plane plane = {};
    auto buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane, i);
    if (!ioctl_ok(fd, VIDIOC_QUERYBUF, &buf, "QUERYBUF cap")) return false;
    void *addr = mmap(nullptr, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, plane.m.mem_offset);
    if (addr == MAP_FAILED) return false;
    capture_buffers[i] = {.addr = addr, .len = plane.length};
    if (!queue_capture_buffer(i)) return false;
  }

  v4l2_requestbuffers in_req = {.count = kInputBufferCount, .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, .memory = V4L2_MEMORY_DMABUF};
  if (!ioctl_ok(fd, VIDIOC_REQBUFS, &in_req, "REQBUFS in") || in_req.count == 0) return false;
  input_slots.resize(in_req.count);

  v4l2_buf_type t_cap = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, t_out = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  if (!ioctl_ok(fd, VIDIOC_STREAMON, &t_cap, "STREAMON cap")) return false;
  capture_streaming = true;
  if (!ioctl_ok(fd, VIDIOC_STREAMON, &t_out, "STREAMON in")) return false;
  output_streaming = true;

  LOGW("using Venus hardware encoder for %s (%dx%d -> %dx%d, stride/uv %u/%u, %d fps)",
       encoder_info.publish_name, in_width, in_height, out_width, out_height, input_stride, input_uv_offset, encoder_info.fps);
  return true;
}

bool VenusEncoder::queue_capture_buffer(unsigned int index) {
  v4l2_plane plane = {.length = static_cast<uint32_t>(capture_buffers[index].len)};
  auto buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane, index);
  return ioctl_ok(fd, VIDIOC_QBUF, &buf, "QBUF cap");
}

void VenusEncoder::cleanup() {
  if (fd < 0) return;
  if (output_streaming) { v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE; ioctl(fd, VIDIOC_STREAMOFF, &t); output_streaming = false; }
  if (capture_streaming) { v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE; ioctl(fd, VIDIOC_STREAMOFF, &t); capture_streaming = false; }
  for (auto &b : capture_buffers) if (b.addr && b.addr != MAP_FAILED) munmap(b.addr, b.len);
  capture_buffers.clear();
  for (auto &slot : input_slots) if (slot.staging.addr && slot.staging.addr != MAP_FAILED) slot.staging.free();
  input_slots.clear();
  in_flight_inputs = 0;
  if (wakeup_fd >= 0) { close(wakeup_fd); wakeup_fd = -1; }
  close(fd); fd = -1; valid = false;
}

void VenusEncoder::wake_dequeue() {
  if (wakeup_fd >= 0) { const uint64_t one = 1; (void)write(wakeup_fd, &one, sizeof(one)); }
}

void VenusEncoder::encoder_open() {
  if (!valid || is_open) return;
  if (wakeup_fd >= 0) { uint64_t d = 0; while (read(wakeup_fd, &d, sizeof(d)) > 0) {} }
  stop_dequeue = false; counter = 0; ++segment_num;
  dequeue_thread = std::thread(&VenusEncoder::dequeue_handler, this);
  is_open = true;
  if (segment_num > 0) request_keyframe();
}

void VenusEncoder::set_bitrate(int bitrate) {
  // Venus VBR crashes on runtime bitrate updates (HFI_PROPERTY_CONFIG_VENC_MAX_BITRATE).
  if (!valid || !is_open || fd < 0 || !constant_bitrate || bitrate <= 0) return;
  bitrate = std::clamp(bitrate, 32'000, 160'000'000);
  bitrate -= bitrate % 100;
  if (bitrate == current_bitrate) return;
  v4l2_control c = {.id = V4L2_CID_MPEG_VIDEO_BITRATE, .value = bitrate};
  if (HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &c)) == 0) current_bitrate = bitrate;
}

void VenusEncoder::request_keyframe() {
  if (!valid || !is_open || fd < 0) return;
  v4l2_control c = {.id = V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME, .value = 0};
  HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &c));
}

bool VenusEncoder::can_direct_import(const VisionBuf *buf) const {
  return buf && buf->fd >= 0 && buf->addr && buf->y == static_cast<uint8_t *>(buf->addr) &&
         buf->uv && buf->stride == input_stride && static_cast<size_t>(buf->uv - buf->y) == input_uv_offset && buf->len >= input_size;
}

bool VenusEncoder::acquire_input_slot(int preferred_fd, bool prefer_staging, unsigned int &index) {
  std::unique_lock lk(input_lock);
  auto find_slot = [&]() -> int {
    int free_unmatched = -1, free_lru = -1;
    uint64_t oldest_seq = UINT64_MAX;
    for (unsigned int i = 0; i < input_slots.size(); ++i) {
      const auto &slot = input_slots[i];
      if (slot.in_use) continue;
      if (preferred_fd >= 0 && slot.bound_fd == preferred_fd) return static_cast<int>(i);
      if (prefer_staging && slot.has_staging()) {
        if (slot.bound_fd == slot.staging.fd) return static_cast<int>(i);
        if (free_unmatched < 0) free_unmatched = static_cast<int>(i);
      } else if ((!prefer_staging && slot.bound_fd < 0 && !slot.has_staging()) || (prefer_staging && slot.bound_fd < 0)) {
        if (free_unmatched < 0) free_unmatched = static_cast<int>(i);
      }
      if (slot.last_released < oldest_seq) { oldest_seq = slot.last_released; free_lru = static_cast<int>(i); }
    }
    return free_unmatched >= 0 ? free_unmatched : free_lru;
  };

  int chosen = find_slot();
  if (chosen < 0) {
    input_waiters.fetch_add(1, std::memory_order_seq_cst);
    const bool ready = input_cv.wait_for(lk, std::chrono::milliseconds(1000), [&] { return (chosen = find_slot()) >= 0; });
    input_waiters.fetch_sub(1, std::memory_order_acq_rel);
    if (!ready) return false;
  }
  index = static_cast<unsigned int>(chosen);
  input_slots[index].in_use = true;
  in_flight_inputs.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

void VenusEncoder::release_input_slot(unsigned int index) {
  bool wake = false;
  {
    std::scoped_lock lk(input_lock);
    if (index < input_slots.size() && input_slots[index].in_use) {
      input_slots[index].in_use = false;
      input_slots[index].last_released = ++release_seq;
      if (in_flight_inputs.load(std::memory_order_relaxed) > 0) in_flight_inputs.fetch_sub(1, std::memory_order_seq_cst);
    }
    wake = input_waiters.load(std::memory_order_seq_cst) > 0;
  }
  if (wake) input_cv.notify_all();
}

bool VenusEncoder::copy_input(VisionBuf *src, VisionBuf &dst) const {
  if (!sync_dma_buffer(src->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ)) return false;
  if (!sync_dma_buffer(dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE)) {
    sync_dma_buffer(src->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    return false;
  }
  for (int r = 0; r < in_height; ++r) memcpy(dst.y + r * input_stride, src->y + r * src->stride, in_width);
  for (int r = 0; r < (in_height + 1) / 2; ++r) memcpy(dst.uv + r * input_stride, src->uv + r * src->stride, in_width);
  return sync_dma_buffer(dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) && sync_dma_buffer(src->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}

int VenusEncoder::encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) {
  if (!valid || !is_open) return -1;
  const bool direct = can_direct_import(buf);
  unsigned int index = 0;
  if (!acquire_input_slot(direct ? buf->fd : -1, !direct, index)) {
    LOGE("Venus encoder %s input queue timed out", encoder_info.publish_name);
    return -1;
  }

  int input_fd = buf->fd;
  size_t input_len = buf->len;
  if (!direct) {
    VisionBuf &staging = input_slots[index].staging;
    if (!input_slots[index].has_staging()) {
      staging.allocate(input_size);
      if (!staging.addr || staging.fd < 0) { staging.fd = -1; release_input_slot(index); return -1; }
      staging.init_yuv(in_width, in_height, input_stride, input_uv_offset);
    }
    if (!copy_input(buf, staging)) { release_input_slot(index); return -1; }
    input_fd = staging.fd; input_len = staging.len;
  }
  input_slots[index].bound_fd = input_fd;

  v4l2_plane plane = {.bytesused = input_size, .length = static_cast<uint32_t>(input_len)};
  plane.m.fd = input_fd;
  auto vbuf = venus_buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, plane, index);
  vbuf.flags = V4L2_BUF_FLAG_TIMESTAMP_COPY;
  vbuf.timestamp = {static_cast<time_t>(extra->timestamp_eof / 1000000000ULL), static_cast<suseconds_t>((extra->timestamp_eof / 1000ULL) % 1000000ULL)};

  { std::scoped_lock lk(extras_lock); extras.push_back(*extra); }
  outstanding.fetch_add(1);
  if (!ioctl_ok(fd, VIDIOC_QBUF, &vbuf, "QBUF in")) {
    { std::scoped_lock lk(extras_lock); if (!extras.empty()) extras.pop_back(); }
    outstanding.fetch_sub(1);
    release_input_slot(index);
    return -1;
  }
  extras_cv.notify_one();
  return counter++;
}

void VenusEncoder::dequeue_handler() {
  util::set_thread_name(("dq-" + std::string(encoder_info.publish_name)).c_str());
  uint32_t index = 0;

  auto wake_waiters = [&] {
    if (input_waiters.load(std::memory_order_seq_cst) > 0) {
      { std::scoped_lock lk(input_lock); }
      input_cv.notify_all();
    }
  };
  auto fail_dequeue = [&] {
    outstanding.store(0, std::memory_order_seq_cst);
    wake_waiters();
    stop_dequeue = true;
  };

  while (!stop_dequeue || outstanding.load() > 0) {
    pollfd pfds[2] = {{.fd = fd, .events = POLLIN | POLLOUT}, {.fd = wakeup_fd, .events = POLLIN}};
    const nfds_t nfds = wakeup_fd >= 0 ? 2 : 1;
    if (int ret = poll(pfds, nfds, 100); ret <= 0) {
      if (ret < 0 && errno != EINTR) LOGE("Venus poll failed: %s", strerror(errno));
      continue;
    }
    if (nfds == 2 && (pfds[1].revents & POLLIN)) { uint64_t d = 0; while (read(wakeup_fd, &d, sizeof(d)) > 0) {} }

    const short revents = pfds[0].revents;
    if (revents & POLLIN) {
      v4l2_plane plane = {};
      for (auto buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane); try_dequeue(fd, buf);
           plane = {}, buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane)) {
        if (buf.index >= capture_buffers.size()) { fail_dequeue(); break; }

        VisionIpcBufExtra extra;
        bool has_meta = false;
        {
          std::unique_lock lk(extras_lock);
          if (extras_cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return !extras.empty(); })) {
            extra = extras.front(); extras.pop_front(); has_meta = true;
          }
        }
        if (has_meta && plane.data_offset <= plane.bytesused && plane.bytesused <= capture_buffers[buf.index].len) {
          auto *data = static_cast<capnp::byte *>(capture_buffers[buf.index].addr) + plane.data_offset;
          const size_t data_size = plane.bytesused - plane.data_offset;
          const unsigned int flags = (buf.flags & V4L2_BUF_FLAG_KEYFRAME) ? buf.flags
              : (buf.flags | (bitstream_is_keyframe(data, data_size, hevc) ? V4L2_BUF_FLAG_KEYFRAME : 0));
          if (codec_header.empty() && (flags & V4L2_BUF_FLAG_KEYFRAME)) codec_header = extract_codec_header(data, data_size, hevc);

          kj::ArrayPtr<capnp::byte> header = {};
          const bool has_hdr = !codec_header.empty() && data_size >= codec_header.size() && memcmp(data, codec_header.data(), codec_header.size()) == 0;
          if ((flags & V4L2_BUF_FLAG_KEYFRAME) && !codec_header.empty()) header = kj::arrayPtr(codec_header.data(), codec_header.size());
          capnp::byte *payload = data;
          size_t payload_size = data_size;
          if (has_hdr) {
            payload_size -= codec_header.size();
            capnp::byte *shifted = data + codec_header.size();
            if (reinterpret_cast<uintptr_t>(shifted) % 8 == 0) {
              payload = shifted;
            } else {
              aligned_payload.resize(payload_size);
              memcpy(aligned_payload.data(), shifted, payload_size);
              payload = aligned_payload.data();
            }
          }
          publisher_publish(segment_num, index++, extra, flags, header, kj::arrayPtr(payload, payload_size));
        }

        unsigned int cur = outstanding.load(std::memory_order_relaxed);
        while (cur > 0 && !outstanding.compare_exchange_weak(cur, cur - 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {}
        if (cur <= 1 && in_flight_inputs.load(std::memory_order_seq_cst) == 0) wake_waiters();
        if (!queue_capture_buffer(buf.index)) fail_dequeue();
      }
    }

    if (revents & POLLOUT) {
      v4l2_plane plane = {};
      for (auto buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, plane); try_dequeue(fd, buf);
           plane = {}, buf = venus_buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, plane)) {
        if (buf.index >= input_slots.size()) { fail_dequeue(); break; }
        release_input_slot(buf.index);
      }
    }

    if (revents & (POLLERR | POLLNVAL)) {
      LOGE("Venus encoder %s poll error: 0x%x", encoder_info.publish_name, revents);
      std::abort();
    }
  }
}

void VenusEncoder::encoder_close() {
  if (!is_open) return;
  {
    std::unique_lock lk(input_lock);
    if (outstanding.load(std::memory_order_seq_cst) > 0 || in_flight_inputs.load(std::memory_order_seq_cst) > 0) {
      input_waiters.fetch_add(1, std::memory_order_seq_cst);
      input_cv.wait_for(lk, std::chrono::milliseconds(2000), [this] {
        return outstanding.load(std::memory_order_seq_cst) == 0 && in_flight_inputs.load(std::memory_order_seq_cst) == 0;
      });
      input_waiters.fetch_sub(1, std::memory_order_acq_rel);
    }
  }
  bool timed_out = outstanding.load() > 0 || in_flight_inputs.load() > 0;
  if (timed_out) {
    LOGE("Venus encoder %s close timed out (%u outstanding, %u in flight)", encoder_info.publish_name, outstanding.load(), in_flight_inputs.load());
    outstanding = 0;
  }
  stop_dequeue = true;
  wake_dequeue();
  if (dequeue_thread.joinable()) dequeue_thread.join();
  if (timed_out) { std::scoped_lock lk(extras_lock); extras.clear(); }
  is_open = false;
}
