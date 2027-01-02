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

bool ioctl_ok(int fd, unsigned long request, void *arg, const char *name) {
  if (HANDLE_EINTR(ioctl(fd, request, arg)) < 0) {
    LOGE("Venus encoder %s failed: %d (%s)", name, errno, strerror(errno));
    return false;
  }
  return true;
}

// Venus uses one plane on each queue. The driver owns capture buffers and imports DMA input buffers.
v4l2_buffer venus_buffer(v4l2_buf_type type, v4l2_plane &plane, uint32_t index = 0) {
  v4l2_buffer buffer = {};
  buffer.index = index;
  buffer.type = type;
  buffer.memory = type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ? V4L2_MEMORY_MMAP : V4L2_MEMORY_DMABUF;
  buffer.m.planes = &plane;
  buffer.length = 1;
  return buffer;
}

bool try_dequeue(int fd, v4l2_buffer &buffer) {
  if (ioctl(fd, VIDIOC_DQBUF, &buffer) == 0) return true;
  if (errno != EAGAIN && errno != EINTR)
    LOGE("Venus encoder VIDIOC_DQBUF type %u failed: %s", buffer.type, strerror(errno));
  return false;
}

bool sync_dma_buffer(int fd, uint64_t flags) {
  struct dma_buf_sync sync = {.flags = flags};
  return HANDLE_EINTR(ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync)) == 0 || errno == ENOTTY;
}

// Offset of the first Annex B NAL unit whose type matches, or size.
template <typename F>
size_t find_nal(const capnp::byte *data, size_t size, bool hevc, F match) {
  for (size_t i = 0; i + 4 < size; ) {
    size_t start_code_size = 0;
    if (data[i] == 0 && data[i + 1] == 0) {
      if (data[i + 2] == 1) {
        start_code_size = 3;
      } else if (data[i + 2] == 0 && data[i + 3] == 1) {
        start_code_size = 4;
      }
    }
    if (start_code_size == 0) {
      ++i;
      continue;
    }

    const uint8_t nal_type =
        hevc ? (data[i + start_code_size] >> 1) & 0x3f
             : data[i + start_code_size] & 0x1f;
    if (match(i, nal_type))
      return i;
    i += start_code_size + 1;
  }
  return size;
}

std::vector<capnp::byte> extract_codec_header(const capnp::byte *data,
                                              size_t size, bool hevc) {
  const size_t end = find_nal(data, size, hevc, [&](size_t i, uint8_t type) {
    return i > 0 && (hevc ? type <= 31 : (type >= 1 && type <= 5));
  });
  return end < size ? std::vector<capnp::byte>(data, data + end) : std::vector<capnp::byte>{};
}

bool bitstream_is_keyframe(const capnp::byte *data, size_t size, bool hevc) {
  bool is_key = false;
  find_nal(data, size, hevc, [&](size_t, uint8_t type) {
    if (hevc ? (type >= 19 && type <= 21) : type == 5) {
      is_key = true;
      return true;
    }
    // Stop at the first VCL slice NAL instead of scanning the full P-frame payload.
    return hevc ? type <= 31 : (type >= 1 && type <= 5);
  });
  return is_key;
}

} // namespace

VenusEncoder::VenusEncoder(const EncoderInfo &encoder_info, int in_width,
                           int in_height)
    : VideoEncoder(encoder_info, in_width, in_height) {
  // Venus can downscale, but it cannot upscale. Keep synthetic and future
  // lower-resolution camera streams on the hardware path.
  out_width = std::min(out_width, in_width);
  out_height = std::min(out_height, in_height);
  valid = initialize();
  if (!valid) {
    cleanup();
    LOGE("Venus encoder initialization failed for %s; encoder disabled",
         encoder_info.publish_name);
  }
}

VenusEncoder::~VenusEncoder() {
  encoder_close();
  cleanup();
}

static int try_open_venus_path(const std::string &path) {
  int candidate =
      HANDLE_EINTR(open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC));
  if (candidate < 0)
    return -1;

  struct v4l2_capability capability = {};
  bool found = ioctl(candidate, VIDIOC_QUERYCAP, &capability) == 0 &&
               strcmp(reinterpret_cast<const char *>(capability.driver),
                      "qcom-venus") == 0 &&
               strstr(reinterpret_cast<const char *>(capability.card),
                      "encoder") != nullptr;
  if (found) {
    LOGD("opened Venus encoder %s", path.c_str());
    return candidate;
  }
  close(candidate);
  return -1;
}

static int open_venus_encoder() {
  static std::mutex cache_lock;
  static std::string cached_path;

  std::string path;
  {
    std::scoped_lock lk(cache_lock);
    path = cached_path;
  }
  if (!path.empty()) {
    int fd = try_open_venus_path(path);
    if (fd >= 0) return fd;
  }

  for (int index = 0; index < 64; ++index) {
    std::string candidate_path = util::string_format("/dev/video%d", index);
    int fd = try_open_venus_path(candidate_path);
    if (fd >= 0) {
      std::scoped_lock lk(cache_lock);
      cached_path = candidate_path;
      return fd;
    }
  }
  return -1;
}

bool VenusEncoder::set_control(uint32_t id, int32_t value, bool required) {
  struct v4l2_control control = {
      .id = id,
      .value = value,
  };
  if (ioctl(fd, VIDIOC_S_CTRL, &control) == 0)
    return true;

  if (required) {
    LOGE("Venus encoder control 0x%x=%d failed: %d (%s)", id, value, errno,
         strerror(errno));
  } else {
    LOGW("Venus encoder optional control 0x%x=%d unavailable: %d (%s)", id,
         value, errno, strerror(errno));
  }
  return !required;
}

bool VenusEncoder::initialize() {
  fd = open_venus_encoder();
  if (fd < 0) {
    LOGE("Qualcomm Venus encoder device not found (Linux must boot at EL2)");
    return false;
  }
  wakeup_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (wakeup_fd < 0) {
    LOGE("Venus encoder eventfd failed: %d (%s)", errno, strerror(errno));
    return false;
  }

  const EncoderSettings settings = encoder_info.get_settings(in_width);
  hevc =
      settings.encode_type == cereal::EncodeIndex::Type::FULL_H_E_V_C;
  constant_bitrate = settings.constant_bitrate;
  current_bitrate = settings.bitrate;

  struct v4l2_format input_format = {};
  input_format.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  input_format.fmt.pix_mp.width = in_width;
  input_format.fmt.pix_mp.height = in_height;
  input_format.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
  input_format.fmt.pix_mp.field = V4L2_FIELD_NONE;
  input_format.fmt.pix_mp.colorspace = V4L2_COLORSPACE_REC709;
  if (!ioctl_ok(fd, VIDIOC_S_FMT, &input_format, "VIDIOC_S_FMT input"))
    return false;

  struct v4l2_format capture_format = {};
  capture_format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  capture_format.fmt.pix_mp.width = out_width;
  capture_format.fmt.pix_mp.height = out_height;
  capture_format.fmt.pix_mp.pixelformat =
      hevc ? V4L2_PIX_FMT_HEVC : V4L2_PIX_FMT_H264;
  capture_format.fmt.pix_mp.field = V4L2_FIELD_NONE;
  if (!ioctl_ok(fd, VIDIOC_S_FMT, &capture_format, "VIDIOC_S_FMT capture"))
    return false;

  struct v4l2_selection crop = {};
  crop.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
  crop.target = V4L2_SEL_TGT_CROP;
  crop.r.width = in_width;
  crop.r.height = in_height;
  if (!ioctl_ok(fd, VIDIOC_S_SELECTION, &crop, "VIDIOC_S_SELECTION crop"))
    return false;

  input_size = input_format.fmt.pix_mp.plane_fmt[0].sizeimage;
  input_stride = input_format.fmt.pix_mp.plane_fmt[0].bytesperline;
  input_uv_offset = input_stride * input_format.fmt.pix_mp.height;
  const unsigned int required_input_size =
      input_uv_offset + input_stride * ((in_height + 1) / 2);
  if (capture_format.fmt.pix_mp.num_planes != 1 ||
      input_format.fmt.pix_mp.num_planes != 1 ||
      capture_format.fmt.pix_mp.plane_fmt[0].sizeimage == 0 ||
      input_size < required_input_size) {
    LOGE("Venus encoder returned invalid buffer geometry");
    return false;
  }

  struct v4l2_streamparm stream_parameters = {};
  stream_parameters.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  stream_parameters.parm.output.timeperframe.numerator = 1;
  stream_parameters.parm.output.timeperframe.denominator = encoder_info.fps;
  if (!ioctl_ok(fd, VIDIOC_S_PARM, &stream_parameters, "VIDIOC_S_PARM"))
    return false;

  if (!set_control(V4L2_CID_MPEG_VIDEO_BITRATE_MODE,
                   settings.constant_bitrate ? V4L2_MPEG_VIDEO_BITRATE_MODE_CBR : V4L2_MPEG_VIDEO_BITRATE_MODE_VBR) ||
      !set_control(V4L2_CID_MPEG_VIDEO_BITRATE, settings.bitrate) ||
      !set_control(V4L2_CID_MPEG_VIDEO_GOP_SIZE, settings.gop_size) ||
      !set_control(V4L2_CID_MPEG_VIDEO_B_FRAMES, settings.b_frames) ||
      !set_control(V4L2_CID_MPEG_VIDEO_HEADER_MODE,
                   V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME)) {
    return false;
  }
  set_control(V4L2_CID_MPEG_VIDEO_BITRATE_PEAK, settings.bitrate, false);
  if (hevc) {
    if (!set_control(V4L2_CID_MPEG_VIDEO_HEVC_PROFILE,
                     V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN) ||
        !set_control(V4L2_CID_MPEG_VIDEO_HEVC_LEVEL,
                     V4L2_MPEG_VIDEO_HEVC_LEVEL_4) ||
        !set_control(V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP, 51)) {
      return false;
    }
  } else {
    set_control(V4L2_CID_MPEG_VIDEO_H264_PROFILE,
                V4L2_MPEG_VIDEO_H264_PROFILE_CONSTRAINED_BASELINE, false);
    set_control(V4L2_CID_MPEG_VIDEO_H264_LEVEL, V4L2_MPEG_VIDEO_H264_LEVEL_3_2,
                false);
    set_control(V4L2_CID_MPEG_VIDEO_H264_LOOP_FILTER_MODE,
                V4L2_MPEG_VIDEO_H264_LOOP_FILTER_MODE_ENABLED, false);
    if (!set_control(V4L2_CID_MPEG_VIDEO_H264_I_PERIOD, 1))
      return false;
  }

  struct v4l2_requestbuffers capture_request = {};
  capture_request.count = kCaptureBufferCount;
  capture_request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  capture_request.memory = V4L2_MEMORY_MMAP;
  if (!ioctl_ok(fd, VIDIOC_REQBUFS, &capture_request,
                "VIDIOC_REQBUFS capture") ||
      capture_request.count == 0) {
    return false;
  }

  capture_buffers.resize(capture_request.count);
  for (unsigned int i = 0; i < capture_buffers.size(); ++i) {
    struct v4l2_plane plane = {};
    auto buffer = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane, i);
    if (!ioctl_ok(fd, VIDIOC_QUERYBUF, &buffer, "VIDIOC_QUERYBUF capture"))
      return false;

    void *addr = mmap(nullptr, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED,
                      fd, plane.m.mem_offset);
    if (addr == MAP_FAILED) {
      LOGE("Venus encoder capture mmap failed: %d (%s)", errno,
           strerror(errno));
      return false;
    }
    capture_buffers[i] = {.addr = addr, .len = plane.length};
    if (!queue_capture_buffer(i))
      return false;
  }

  struct v4l2_requestbuffers input_request = {};
  input_request.count = kInputBufferCount;
  input_request.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  input_request.memory = V4L2_MEMORY_DMABUF;
  if (!ioctl_ok(fd, VIDIOC_REQBUFS, &input_request, "VIDIOC_REQBUFS input") ||
      input_request.count == 0) {
    return false;
  }
  input_slots.resize(input_request.count);

  v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  if (!ioctl_ok(fd, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON capture"))
    return false;
  capture_streaming = true;
  type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  if (!ioctl_ok(fd, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON input"))
    return false;
  output_streaming = true;

  LOGW("using Venus hardware encoder for %s (%dx%d to %dx%d, input stride/uv %u/%u, %d fps)",
       encoder_info.publish_name, in_width, in_height, out_width, out_height,
       input_stride, input_uv_offset, encoder_info.fps);
  return true;
}

bool VenusEncoder::queue_capture_buffer(unsigned int index) {
  struct v4l2_plane plane = {};
  plane.length = capture_buffers[index].len;
  auto buffer = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane, index);
  return ioctl_ok(fd, VIDIOC_QBUF, &buffer, "VIDIOC_QBUF capture");
}

void VenusEncoder::cleanup() {
  if (fd < 0)
    return;

  if (output_streaming) {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    output_streaming = false;
  }
  if (capture_streaming) {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    capture_streaming = false;
  }

  for (auto &buffer : capture_buffers) {
    if (buffer.addr != nullptr && buffer.addr != MAP_FAILED)
      munmap(buffer.addr, buffer.len);
  }
  capture_buffers.clear();
  for (auto &slot : input_slots) {
    if (slot.staging.addr != nullptr && slot.staging.addr != MAP_FAILED)
      slot.staging.free();
  }
  input_slots.clear();
  in_flight_inputs = 0;
  if (wakeup_fd >= 0) {
    close(wakeup_fd);
    wakeup_fd = -1;
  }
  close(fd);
  fd = -1;
  valid = false;
}

void VenusEncoder::wake_dequeue() {
  if (wakeup_fd < 0)
    return;
  const uint64_t one = 1;
  ssize_t ret = write(wakeup_fd, &one, sizeof(one));
  (void)ret;
}

void VenusEncoder::encoder_open() {
  if (!valid || is_open)
    return;
  if (wakeup_fd >= 0) {
    uint64_t drained = 0;
    while (read(wakeup_fd, &drained, sizeof(drained)) > 0) {
    }
  }
  stop_dequeue = false;
  counter = 0;
  ++segment_num;
  dequeue_thread = std::thread(&VenusEncoder::dequeue_handler, this);
  is_open = true;
  if (segment_num > 0) {
    request_keyframe();
  }
}

void VenusEncoder::set_bitrate(int bitrate) {
  if (!valid || !is_open || fd < 0)
    return;
  // Runtime bitrate updates in Venus VBR mode can trigger firmware Err_Fatal
  // because the driver never updates HFI_PROPERTY_CONFIG_VENC_MAX_BITRATE.
  if (!constant_bitrate)
    return;
  if (bitrate <= 0) {
    LOGE("invalid Venus encoder bitrate %d", bitrate);
    return;
  }
  // Venus driver accepts [32000, 160000000] in steps of 100 bps.
  bitrate = std::clamp(bitrate, 32'000, 160'000'000);
  bitrate -= bitrate % 100;
  if (bitrate == current_bitrate)
    return;

  struct v4l2_control control = {
      .id = V4L2_CID_MPEG_VIDEO_BITRATE,
      .value = bitrate,
  };
  if (HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &control)) < 0) {
    LOGE("Venus encoder %s set_bitrate(%d) failed: %d (%s)",
         encoder_info.publish_name, bitrate, errno, strerror(errno));
    return;
  }
  current_bitrate = bitrate;
}

void VenusEncoder::request_keyframe() {
  if (!valid || !is_open || fd < 0)
    return;

  struct v4l2_control control = {
      .id = V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME,
      .value = 0,
  };
  if (HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &control)) < 0) {
    LOGE("Venus encoder %s request_keyframe failed: %d (%s)",
         encoder_info.publish_name, errno, strerror(errno));
  }
}

bool VenusEncoder::can_direct_import(const VisionBuf *buf) const {
  return buf != nullptr && buf->fd >= 0 && buf->addr != nullptr &&
         buf->y == static_cast<uint8_t *>(buf->addr) && buf->uv != nullptr &&
         buf->stride == input_stride &&
         static_cast<size_t>(buf->uv - buf->y) == input_uv_offset &&
         buf->len >= input_size;
}

bool VenusEncoder::acquire_input_slot(int preferred_fd, bool prefer_staging,
                                      unsigned int &index) {
  std::unique_lock lk(input_lock);
  auto find_slot = [&]() -> int {
    int free_unmatched = -1;
    int free_lru = -1;
    uint64_t oldest_seq = UINT64_MAX;
    for (unsigned int i = 0; i < input_slots.size(); ++i) {
      const auto &slot = input_slots[i];
      if (slot.in_use) continue;
      if (preferred_fd >= 0 && slot.bound_fd == preferred_fd)
        return static_cast<int>(i);
      if (prefer_staging && slot.has_staging()) {
        if (slot.bound_fd == slot.staging.fd) return static_cast<int>(i);
        if (free_unmatched < 0) free_unmatched = static_cast<int>(i);
      } else if (!prefer_staging && slot.bound_fd < 0 && !slot.has_staging()) {
        if (free_unmatched < 0) free_unmatched = static_cast<int>(i);
      } else if (prefer_staging && slot.bound_fd < 0 && free_unmatched < 0) {
        free_unmatched = static_cast<int>(i);
      }
      if (slot.last_released < oldest_seq) {
        oldest_seq = slot.last_released;
        free_lru = static_cast<int>(i);
      }
    }
    return free_unmatched >= 0 ? free_unmatched : free_lru;
  };

  int chosen = find_slot();
  if (chosen < 0) {
    input_waiters.fetch_add(1, std::memory_order_seq_cst);
    const bool ready = input_cv.wait_for(lk, std::chrono::milliseconds(1000), [&] {
      chosen = find_slot();
      return chosen >= 0;
    });
    input_waiters.fetch_sub(1, std::memory_order_acq_rel);
    if (!ready) {
      return false;
    }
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
      if (in_flight_inputs.load(std::memory_order_relaxed) > 0)
        in_flight_inputs.fetch_sub(1, std::memory_order_seq_cst);
    }
    wake = input_waiters.load(std::memory_order_seq_cst) > 0;
  }
  if (wake) input_cv.notify_all();
}

bool VenusEncoder::copy_input(VisionBuf *source, VisionBuf &destination) const {
  if (!sync_dma_buffer(source->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ)) {
    LOGE("failed to begin Venus DMA buffer synchronization");
    return false;
  }
  if (!sync_dma_buffer(destination.fd,
                       DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE)) {
    sync_dma_buffer(source->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    LOGE("failed to begin Venus DMA buffer synchronization");
    return false;
  }

  for (int row = 0; row < in_height; ++row) {
    memcpy(destination.y + row * input_stride,
           source->y + row * source->stride, in_width);
  }
  for (int row = 0; row < (in_height + 1) / 2; ++row) {
    memcpy(destination.uv + row * input_stride,
           source->uv + row * source->stride, in_width);
  }

  const bool destination_ok =
      sync_dma_buffer(destination.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  const bool source_ok =
      sync_dma_buffer(source->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
  if (!destination_ok || !source_ok) {
    LOGE("failed to finish Venus DMA buffer synchronization");
    return false;
  }
  return true;
}

int VenusEncoder::encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) {
  if (!valid || !is_open)
    return -1;

  const bool direct = can_direct_import(buf);
  unsigned int index = 0;
  if (!acquire_input_slot(direct ? buf->fd : -1, !direct, index)) {
    LOGE("Venus encoder %s input queue timed out", encoder_info.publish_name);
    return -1;
  }

  int input_fd = -1;
  size_t input_len = 0;
  if (direct) {
    input_fd = buf->fd;
    input_len = buf->len;
  } else {
    VisionBuf &staging = input_slots[index].staging;
    if (!input_slots[index].has_staging()) {
      staging.allocate(input_size);
      if (staging.addr == nullptr || staging.fd < 0) {
        staging.fd = -1;
        LOGE("failed to allocate Venus DMA staging buffer %u", index);
        release_input_slot(index);
        return -1;
      }
      staging.init_yuv(in_width, in_height, input_stride, input_uv_offset);
    }
    if (!copy_input(buf, staging)) {
      release_input_slot(index);
      return -1;
    }
    input_fd = staging.fd;
    input_len = staging.len;
  }
  input_slots[index].bound_fd = input_fd;

  struct v4l2_plane plane = {};
  plane.bytesused = input_size;
  plane.length = input_len;
  plane.m.fd = input_fd;
  auto buffer = venus_buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, plane, index);
  buffer.flags = V4L2_BUF_FLAG_TIMESTAMP_COPY;
  buffer.timestamp.tv_sec = extra->timestamp_eof / 1000000000ULL;
  buffer.timestamp.tv_usec = (extra->timestamp_eof / 1000ULL) % 1000000ULL;

  {
    std::scoped_lock lk(extras_lock);
    extras.push_back(*extra);
  }
  outstanding.fetch_add(1);
  if (!ioctl_ok(fd, VIDIOC_QBUF, &buffer, "VIDIOC_QBUF input")) {
    {
      std::scoped_lock lk(extras_lock);
      if (!extras.empty()) extras.pop_back();
    }
    outstanding.fetch_sub(1);
    release_input_slot(index);
    return -1;
  }
  extras_cv.notify_one();
  return counter++;
}

void VenusEncoder::dequeue_handler() {
  util::set_thread_name(
      ("dq-" + std::string(encoder_info.publish_name)).c_str());
  uint32_t index = 0;

  while (!stop_dequeue || outstanding.load() > 0) {
    struct pollfd poll_fds[2] = {
        {.fd = fd, .events = POLLIN | POLLOUT},
        {.fd = wakeup_fd, .events = POLLIN},
    };
    const nfds_t nfds = wakeup_fd >= 0 ? 2 : 1;
    int ret = poll(poll_fds, nfds, 100);
    if (ret < 0) {
      if (errno != EINTR)
        LOGE("Venus encoder poll failed: %d (%s)", errno, strerror(errno));
      continue;
    }
    if (ret == 0)
      continue;

    if (nfds == 2 && (poll_fds[1].revents & POLLIN)) {
      uint64_t drained = 0;
      while (read(wakeup_fd, &drained, sizeof(drained)) > 0) {
      }
    }

    const short revents = poll_fds[0].revents;
    if (revents & POLLIN) {
      while (true) {
        struct v4l2_plane plane = {};
        auto buffer = venus_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, plane);
        if (!try_dequeue(fd, buffer)) break;

        VisionIpcBufExtra extra;
        if (buffer.index >= capture_buffers.size()) {
          LOGE("Venus encoder returned invalid capture index %u", buffer.index);
          outstanding.store(0, std::memory_order_seq_cst);
          if (input_waiters.load(std::memory_order_seq_cst) > 0) {
            {
              std::scoped_lock lk(input_lock);
            }
            input_cv.notify_all();
          }
          stop_dequeue = true;
          break;
        }
        bool has_metadata = false;
        {
          std::unique_lock lk(extras_lock);
          if (extras_cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return !extras.empty(); })) {
            extra = extras.front();
            extras.pop_front();
            has_metadata = true;
          }
        }
        const bool valid_buffer = plane.data_offset <= plane.bytesused &&
                                  plane.bytesused <= capture_buffers[buffer.index].len;
        if (!valid_buffer) {
          LOGE("Venus encoder returned an invalid capture buffer");
        } else if (!has_metadata) {
          LOGE("Venus encoder produced a frame without metadata");
        } else {
          auto *data = static_cast<capnp::byte *>(
                           capture_buffers[buffer.index].addr) +
                       plane.data_offset;
          const size_t data_size = plane.bytesused - plane.data_offset;
          const unsigned int flags =
              (buffer.flags & V4L2_BUF_FLAG_KEYFRAME)
                  ? buffer.flags
                  : (buffer.flags | (bitstream_is_keyframe(data, data_size, hevc)
                                         ? V4L2_BUF_FLAG_KEYFRAME
                                         : 0));
          // Some initial frames lack SPS/PPS (or VPS/SPS/PPS). Retry on each
          // keyframe until the segment has a usable codec header.
          if (codec_header.empty() && (flags & V4L2_BUF_FLAG_KEYFRAME))
            codec_header = extract_codec_header(data, data_size, hevc);

          kj::ArrayPtr<capnp::byte> header = {};
          const bool data_has_header =
              !codec_header.empty() && data_size >= codec_header.size() &&
              memcmp(data, codec_header.data(), codec_header.size()) == 0;
          if ((flags & V4L2_BUF_FLAG_KEYFRAME) && !codec_header.empty())
            header = kj::arrayPtr(codec_header.data(), codec_header.size());
          capnp::byte *payload = data;
          size_t payload_size = data_size;
          if (data_has_header) {
            payload_size -= codec_header.size();
            capnp::byte *shifted = data + codec_header.size();
            if (reinterpret_cast<uintptr_t>(shifted) % 8 == 0) {
              payload = shifted;
            } else {
              // Copy once into cached RAM instead of in-place memmove inside DMA mmap.
              aligned_payload.resize(payload_size);
              memcpy(aligned_payload.data(), shifted, payload_size);
              payload = aligned_payload.data();
            }
          }
          publisher_publish(segment_num, index++, extra, flags, header, kj::arrayPtr(payload, payload_size));
        }
        // Lock-free decrement on the hot path; seq_cst pairs with encoder_close()
        // incrementing input_waiters before re-checking outstanding under input_lock.
        unsigned int cur = outstanding.load(std::memory_order_relaxed);
        while (cur > 0 && !outstanding.compare_exchange_weak(
                              cur, cur - 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
        }
        const unsigned int rem = cur > 0 ? cur - 1 : 0;
        if (rem == 0 && input_waiters.load(std::memory_order_seq_cst) > 0 &&
            in_flight_inputs.load(std::memory_order_seq_cst) == 0) {
          {
            std::scoped_lock lk(input_lock);
          }
          input_cv.notify_all();
        }
        if (!queue_capture_buffer(buffer.index)) {
          outstanding.store(0, std::memory_order_seq_cst);
          if (input_waiters.load(std::memory_order_seq_cst) > 0) {
            {
              std::scoped_lock lk(input_lock);
            }
            input_cv.notify_all();
          }
          stop_dequeue = true;
        }
      }
    }

    if (revents & POLLOUT) {
      while (true) {
        struct v4l2_plane plane = {};
        auto buffer = venus_buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, plane);
        if (!try_dequeue(fd, buffer)) break;
        if (buffer.index >= input_slots.size()) {
          LOGE("Venus encoder returned invalid input index %u", buffer.index);
          outstanding.store(0, std::memory_order_seq_cst);
          if (input_waiters.load(std::memory_order_seq_cst) > 0) {
            {
              std::scoped_lock lk(input_lock);
            }
            input_cv.notify_all();
          }
          stop_dequeue = true;
          break;
        }
        release_input_slot(buffer.index);
      }
    }

    if (revents & (POLLERR | POLLNVAL)) {
      LOGE("Venus encoder %s poll error: 0x%x", encoder_info.publish_name,
           revents);
      std::abort();
    }
  }
}

void VenusEncoder::encoder_close() {
  if (!is_open)
    return;

  {
    std::unique_lock lk(input_lock);
    if (outstanding.load(std::memory_order_seq_cst) > 0 ||
        in_flight_inputs.load(std::memory_order_seq_cst) > 0) {
      input_waiters.fetch_add(1, std::memory_order_seq_cst);
      input_cv.wait_for(lk, std::chrono::milliseconds(2000), [this] {
        return outstanding.load(std::memory_order_seq_cst) == 0 &&
               in_flight_inputs.load(std::memory_order_seq_cst) == 0;
      });
      input_waiters.fetch_sub(1, std::memory_order_acq_rel);
    }
  }
  bool timed_out = false;
  if (outstanding.load() > 0 || in_flight_inputs.load() > 0) {
    LOGE("Venus encoder %s close timed out with %u frames outstanding and "
         "%u/%zu input buffers in flight",
         encoder_info.publish_name, outstanding.load(),
         in_flight_inputs.load(), input_slots.size());
    outstanding = 0;
    timed_out = true;
  }
  stop_dequeue = true;
  wake_dequeue();
  if (dequeue_thread.joinable())
    dequeue_thread.join();
  if (timed_out) {
    std::scoped_lock lk(extras_lock);
    extras.clear();
  }
  is_open = false;
}
