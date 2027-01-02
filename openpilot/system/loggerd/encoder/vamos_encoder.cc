// Thin encoderd client for VamOS `encd` (`/run/vamos/encd.sock`).
// Registers VisionBuf DMA-BUF FDs once via SCM_RIGHTS, maps the 8-byte-aligned
// memfd output ring, and publishes Cap'n Proto packets zero-copy.

#include "system/loggerd/encoder/vamos_encoder.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "common/hardware/asius/vamos_ipc.h"
#include "common/swaglog.h"

namespace {

constexpr const char *ENCD_SOCK = "/run/vamos/encd.sock";
constexpr uint16_t OP_OPEN_SESSION = 0x0001;
constexpr uint16_t OP_REGISTER_BUFS = 0x0002;
constexpr uint16_t OP_ENCODE_FRAME = 0x0003;
constexpr uint16_t OP_SET_BITRATE = 0x0004;
constexpr uint16_t OP_FORCE_KEYFRAME = 0x0005;
constexpr uint16_t OP_FLUSH = 0x0006;
constexpr uint16_t OP_ENCODED_PACKET = 0x0010;
constexpr uint16_t OP_FLUSH_DONE = 0x0011;
constexpr uint16_t OP_ERROR = 0x00ff;

struct EncOpenReq {
  uint32_t in_width, in_height, out_width, out_height, fps, bitrate, gop_size, b_frames;
  uint32_t buf_stride, buf_uv_offset, buf_len;
  uint8_t hevc, constant_bitrate, pad[2];
};
static_assert(sizeof(EncOpenReq) == 48);

struct EncOpenReply {
  uint32_t input_stride, input_uv_offset, input_size, ring_size;
  uint8_t direct_import, pad[3];
};
static_assert(sizeof(EncOpenReply) == 20);

struct EncFrameMeta {
  uint64_t timestamp_sof, timestamp_eof;
  uint32_t frame_id, slot_id;
};
static_assert(sizeof(EncFrameMeta) == 24);

struct EncPacketNotice {
  uint64_t timestamp_sof, timestamp_eof;
  uint32_t frame_id, flags, header_offset, header_len, payload_offset, payload_len;
};
static_assert(sizeof(EncPacketNotice) == 40);

}  // namespace

VamosEncoder::VamosEncoder(const EncoderInfo &encoder_info, int in_width, int in_height)
    : VideoEncoder(encoder_info, in_width, in_height) {
  const auto settings = encoder_info.get_settings(in_width);
  hevc = settings.encode_type == cereal::EncodeIndex::Type::FULL_H_E_V_C;
  constant_bitrate = settings.constant_bitrate;
  current_bitrate = settings.bitrate;
}

VamosEncoder::~VamosEncoder() {
  encoder_close();
  teardown();
}

void VamosEncoder::register_buffers(const VisionBuf *bufs, size_t count) {
  if (bufs == nullptr || count == 0) return;
  buf_stride = static_cast<uint32_t>(bufs[0].stride);
  buf_uv_offset = static_cast<uint32_t>(bufs[0].uv_offset);
  buf_len = static_cast<uint32_t>(bufs[0].len);
  registered_fds.clear();
  registered_fds.reserve(count);
  for (size_t i = 0; i < count; ++i) registered_fds.push_back(bufs[i].fd);
}

bool VamosEncoder::connect_and_open() {
  if (session_ready) return true;
  if (registered_fds.empty()) {
    LOGE("VamosEncoder %s: no VisionBufs registered", encoder_info.publish_name);
    return false;
  }

  sock_fd = vamos_ipc::connect_unix(ENCD_SOCK);
  if (sock_fd < 0) {
    LOGE("VamosEncoder %s: connect %s failed: %s", encoder_info.publish_name, ENCD_SOCK, strerror(errno));
    return false;
  }

  const auto settings = encoder_info.get_settings(in_width);
  EncOpenReq req = {
    static_cast<uint32_t>(in_width), static_cast<uint32_t>(in_height),
    static_cast<uint32_t>(out_width), static_cast<uint32_t>(out_height),
    static_cast<uint32_t>(encoder_info.fps), static_cast<uint32_t>(settings.bitrate),
    static_cast<uint32_t>(settings.gop_size), static_cast<uint32_t>(settings.b_frames),
    buf_stride, buf_uv_offset, buf_len,
    static_cast<uint8_t>(hevc ? 1 : 0), static_cast<uint8_t>(constant_bitrate ? 1 : 0), {0, 0},
  };
  if (!vamos_ipc::send_frame(sock_fd, OP_OPEN_SESSION, &req, sizeof(req))) {
    teardown();
    return false;
  }

  vamos_ipc::FrameHdr rhdr = {};
  std::vector<int> fds;
  if (!vamos_ipc::recv_exact_with_fds(sock_fd, &rhdr, sizeof(rhdr), fds)) {
    teardown();
    return false;
  }
  std::vector<uint8_t> rbuf(rhdr.len);
  if ((rhdr.len > 0 && !vamos_ipc::recv_exact_with_fds(sock_fd, rbuf.data(), rhdr.len, fds)) ||
      rhdr.opcode != OP_OPEN_SESSION || rbuf.size() != sizeof(EncOpenReply) || fds.empty()) {
    for (int f : fds) close(f);
    LOGE("VamosEncoder %s: OP_OPEN_SESSION failed (op=0x%x)", encoder_info.publish_name, rhdr.opcode);
    teardown();
    return false;
  }

  EncOpenReply reply = {};
  memcpy(&reply, rbuf.data(), sizeof(reply));
  ring_fd = fds[0];
  for (size_t i = 1; i < fds.size(); ++i) close(fds[i]);
  ring_size = reply.ring_size;
  void *mapped = mmap(nullptr, ring_size, PROT_READ, MAP_SHARED, ring_fd, 0);
  if (mapped == MAP_FAILED) {
    LOGE("VamosEncoder %s: mmap ring failed: %s", encoder_info.publish_name, strerror(errno));
    teardown();
    return false;
  }
  ring_addr = static_cast<uint8_t *>(mapped);

  vamos_ipc::FrameHdr ahdr = {};
  if (!vamos_ipc::send_frame_with_fds(sock_fd, OP_REGISTER_BUFS, nullptr, 0, registered_fds) ||
      !vamos_ipc::recv_exact(sock_fd, &ahdr, sizeof(ahdr)) || ahdr.opcode != OP_REGISTER_BUFS) {
    LOGE("VamosEncoder %s: OP_REGISTER_BUFS failed", encoder_info.publish_name);
    teardown();
    return false;
  }

  stop_reader = false;
  reader_thread = std::thread(&VamosEncoder::reader_loop, this);
  session_ready = true;
  LOGW("VamosEncoder %s ready %dx%d -> %dx%d direct=%u ring=%zu",
       encoder_info.publish_name, in_width, in_height, out_width, out_height, reply.direct_import, ring_size);
  return true;
}

void VamosEncoder::teardown() {
  stop_reader = true;
  if (sock_fd >= 0) shutdown(sock_fd, SHUT_RDWR);
  if (reader_thread.joinable()) reader_thread.join();
  if (sock_fd >= 0) {
    close(sock_fd);
    sock_fd = -1;
  }
  if (ring_addr != nullptr) {
    munmap(ring_addr, ring_size);
    ring_addr = nullptr;
    ring_size = 0;
  }
  if (ring_fd >= 0) {
    close(ring_fd);
    ring_fd = -1;
  }
  session_ready = false;
}

void VamosEncoder::reader_loop() {
  uint8_t buf[512];
  size_t len = 0;
  auto ensure = [&](size_t need) -> bool {
    while (len < need) {
      ssize_t n = recv(sock_fd, buf + len, sizeof(buf) - len, 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      len += static_cast<size_t>(n);
    }
    return true;
  };
  auto take = [&](void *dst, size_t n) -> bool {
    uint8_t *out = static_cast<uint8_t *>(dst);
    size_t buffered = std::min(n, len);
    if (buffered > 0) {
      if (out != nullptr) memcpy(out, buf, buffered);
      if (buffered < len) memmove(buf, buf + buffered, len - buffered);
      len -= buffered;
    }
    if (buffered == n) return true;
    if (out != nullptr) return vamos_ipc::recv_exact(sock_fd, out + buffered, n - buffered);
    uint8_t tmp[64];
    for (size_t rem = n - buffered; rem > 0;) {
      size_t chunk = std::min(rem, sizeof(tmp));
      if (!vamos_ipc::recv_exact(sock_fd, tmp, chunk)) return false;
      rem -= chunk;
    }
    return true;
  };

  while (!stop_reader) {
    if (!ensure(sizeof(vamos_ipc::FrameHdr))) break;
    vamos_ipc::FrameHdr hdr = {};
    take(&hdr, sizeof(hdr));

    if (hdr.opcode == OP_ENCODED_PACKET && hdr.len == sizeof(EncPacketNotice)) {
      if (!ensure(sizeof(EncPacketNotice))) break;
      EncPacketNotice pkt = {};
      take(&pkt, sizeof(pkt));
      if (pkt.payload_offset + pkt.payload_len > ring_size ||
          pkt.header_offset + pkt.header_len > ring_size) {
        continue;
      }
      VisionIpcBufExtra extra = {pkt.frame_id, pkt.timestamp_sof, pkt.timestamp_eof};
      kj::ArrayPtr<capnp::byte> header_ptr(
          pkt.header_len > 0 ? reinterpret_cast<capnp::byte *>(ring_addr + pkt.header_offset) : nullptr,
          pkt.header_len);
      kj::ArrayPtr<capnp::byte> data_ptr(
          reinterpret_cast<capnp::byte *>(ring_addr + pkt.payload_offset), pkt.payload_len);
      publisher_publish(segment_num, counter++, extra, pkt.flags, header_ptr, data_ptr);
    } else if (hdr.opcode == OP_FLUSH_DONE) {
      if (!take(nullptr, hdr.len)) break;
      {
        std::lock_guard lk(flush_lock);
        flush_done = true;
      }
      flush_cv.notify_all();
    } else if (hdr.opcode == OP_ERROR) {
      std::string err(hdr.len, '\0');
      if (!take(err.data(), hdr.len)) break;
      LOGE("VamosEncoder %s error: %s", encoder_info.publish_name, err.c_str());
      break;
    } else if (hdr.len > 0 && !take(nullptr, hdr.len)) {
      break;
    }
  }
  {
    std::lock_guard lk(flush_lock);
    flush_done = true;
  }
  flush_cv.notify_all();
}

void VamosEncoder::encoder_open() {
  if (is_open) return;
  segment_num++;
  counter = 0;
  is_open = connect_and_open();
}

void VamosEncoder::encoder_close() {
  if (!is_open) return;
  is_open = false;
  if (!session_ready || sock_fd < 0) return;

  {
    std::lock_guard lk(flush_lock);
    flush_done = false;
  }
  uint8_t mode = 1;
  bool sent = false;
  {
    std::lock_guard lk(write_lock);
    sent = vamos_ipc::send_frame(sock_fd, OP_FLUSH, &mode, sizeof(mode));
  }
  if (sent) {
    std::unique_lock lk(flush_lock);
    flush_cv.wait_for(lk, std::chrono::milliseconds(2500), [&] { return flush_done; });
  } else {
    teardown();
  }
}

void VamosEncoder::set_bitrate(int bitrate) {
  if (!session_ready || !constant_bitrate || bitrate <= 0 || bitrate == current_bitrate) return;
  current_bitrate = bitrate;
  int32_t br = bitrate;
  std::lock_guard lk(write_lock);
  vamos_ipc::send_frame(sock_fd, OP_SET_BITRATE, &br, sizeof(br));
}

void VamosEncoder::request_keyframe() {
  if (!session_ready) return;
  std::lock_guard lk(write_lock);
  vamos_ipc::send_frame(sock_fd, OP_FORCE_KEYFRAME);
}

int VamosEncoder::encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) {
  if (!is_open || !session_ready || buf == nullptr || extra == nullptr) return -1;
  EncFrameMeta meta = {extra->timestamp_sof, extra->timestamp_eof, extra->frame_id, static_cast<uint32_t>(buf->idx)};
  std::lock_guard lk(write_lock);
  return vamos_ipc::send_frame(sock_fd, OP_ENCODE_FRAME, &meta, sizeof(meta)) ? counter : -1;
}
