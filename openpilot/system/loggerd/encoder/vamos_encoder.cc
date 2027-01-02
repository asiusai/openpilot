// Thin encoderd client for VamOS `encd` (`/run/vamos/encd.sock`).
// Registers VisionBuf DMA-BUF FDs once via SCM_RIGHTS, maps the 8-byte-aligned
// memfd output ring, and publishes Cap'n Proto packets zero-copy.

#include "system/loggerd/encoder/vamos_encoder.h"

#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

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

struct __attribute__((packed)) FrameHdr {
  uint32_t len;
  uint16_t opcode;
  uint16_t flags;
};
static_assert(sizeof(FrameHdr) == 8);

struct EncOpenReq {
  uint32_t in_width;
  uint32_t in_height;
  uint32_t out_width;
  uint32_t out_height;
  uint32_t fps;
  uint32_t bitrate;
  uint32_t gop_size;
  uint32_t b_frames;
  uint32_t buf_stride;
  uint32_t buf_uv_offset;
  uint32_t buf_len;
  uint8_t hevc;
  uint8_t constant_bitrate;
  uint8_t pad[2];
};
static_assert(sizeof(EncOpenReq) == 48);

struct EncOpenReply {
  uint32_t input_stride;
  uint32_t input_uv_offset;
  uint32_t input_size;
  uint32_t ring_size;
  uint8_t direct_import;
  uint8_t pad[3];
};
static_assert(sizeof(EncOpenReply) == 20);

struct EncFrameMeta {
  uint64_t timestamp_sof;
  uint64_t timestamp_eof;
  uint32_t frame_id;
  uint32_t slot_id;
};
static_assert(sizeof(EncFrameMeta) == 24);

struct EncPacketNotice {
  uint64_t timestamp_sof;
  uint64_t timestamp_eof;
  uint32_t frame_id;
  uint32_t flags;
  uint32_t header_offset;
  uint32_t header_len;
  uint32_t payload_offset;
  uint32_t payload_len;
};
static_assert(sizeof(EncPacketNotice) == 40);

bool send_all(int fd, const void *buf, size_t len) {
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

bool send_frame_with_fds(int fd, uint16_t op, const void *payload, size_t len, const std::vector<int> &fds) {
  FrameHdr hdr = {static_cast<uint32_t>(len), op, 0};
  std::vector<uint8_t> msg(sizeof(hdr) + len);
  memcpy(msg.data(), &hdr, sizeof(hdr));
  if (len > 0) memcpy(msg.data() + sizeof(hdr), payload, len);

  struct iovec iov = {msg.data(), msg.size()};
  struct msghdr m = {};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;

  std::vector<char> cmsg_buf;
  if (!fds.empty()) {
    size_t fd_bytes = fds.size() * sizeof(int);
    cmsg_buf.resize(CMSG_SPACE(fd_bytes));
    m.msg_control = cmsg_buf.data();
    m.msg_controllen = cmsg_buf.size();
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&m);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(fd_bytes);
    memcpy(CMSG_DATA(cmsg), fds.data(), fd_bytes);
  }
  while (true) {
    ssize_t n = sendmsg(fd, &m, MSG_NOSIGNAL);
    if (n == static_cast<ssize_t>(msg.size())) return true;
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
}

bool recv_exact_with_fds(int fd, void *buf, size_t len, std::vector<int> &fds_out) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t off = 0;
  char cmsg_buf[CMSG_SPACE(sizeof(int) * 8)];
  while (off < len) {
    struct iovec iov = {p + off, len - off};
    struct msghdr m = {};
    m.msg_iov = &iov;
    m.msg_iovlen = 1;
    m.msg_control = cmsg_buf;
    m.msg_controllen = sizeof(cmsg_buf);
    ssize_t n = recvmsg(fd, &m, MSG_CMSG_CLOEXEC);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&m); cmsg != nullptr; cmsg = CMSG_NXTHDR(&m, cmsg)) {
      if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        const int *rfds = reinterpret_cast<const int *>(CMSG_DATA(cmsg));
        for (size_t i = 0; i < count; ++i) fds_out.push_back(rfds[i]);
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
  for (size_t i = 0; i < count; ++i) {
    registered_fds.push_back(bufs[i].fd);
  }
}

bool VamosEncoder::connect_and_open() {
  if (session_ready) return true;
  if (registered_fds.empty()) {
    LOGE("VamosEncoder %s: no VisionBufs registered", encoder_info.publish_name);
    return false;
  }

  sock_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (sock_fd < 0) return false;

  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, ENCD_SOCK, sizeof(addr.sun_path) - 1);
  if (connect(sock_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
    LOGE("VamosEncoder %s: connect %s failed: %s", encoder_info.publish_name, ENCD_SOCK, strerror(errno));
    teardown();
    return false;
  }

  const auto settings = encoder_info.get_settings(in_width);
  EncOpenReq req = {};
  req.in_width = static_cast<uint32_t>(in_width);
  req.in_height = static_cast<uint32_t>(in_height);
  req.out_width = static_cast<uint32_t>(out_width);
  req.out_height = static_cast<uint32_t>(out_height);
  req.fps = static_cast<uint32_t>(encoder_info.fps);
  req.bitrate = static_cast<uint32_t>(settings.bitrate);
  req.gop_size = static_cast<uint32_t>(settings.gop_size);
  req.b_frames = static_cast<uint32_t>(settings.b_frames);
  req.buf_stride = buf_stride;
  req.buf_uv_offset = buf_uv_offset;
  req.buf_len = buf_len;
  req.hevc = hevc ? 1 : 0;
  req.constant_bitrate = constant_bitrate ? 1 : 0;

  FrameHdr ohdr = {sizeof(req), OP_OPEN_SESSION, 0};
  if (!send_all(sock_fd, &ohdr, sizeof(ohdr)) || !send_all(sock_fd, &req, sizeof(req))) {
    teardown();
    return false;
  }

  FrameHdr rhdr = {};
  std::vector<int> fds;
  if (!recv_exact_with_fds(sock_fd, &rhdr, sizeof(rhdr), fds)) {
    teardown();
    return false;
  }
  std::vector<uint8_t> rbuf(rhdr.len);
  if (rhdr.len > 0 && !recv_exact_with_fds(sock_fd, rbuf.data(), rhdr.len, fds)) {
    for (int f : fds) close(f);
    teardown();
    return false;
  }
  if (rhdr.opcode != OP_OPEN_SESSION || rbuf.size() != sizeof(EncOpenReply) || fds.empty()) {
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

  if (!send_frame_with_fds(sock_fd, OP_REGISTER_BUFS, nullptr, 0, registered_fds)) {
    LOGE("VamosEncoder %s: OP_REGISTER_BUFS send failed", encoder_info.publish_name);
    teardown();
    return false;
  }
  FrameHdr ahdr = {};
  if (!recv_exact(sock_fd, &ahdr, sizeof(ahdr)) || ahdr.opcode != OP_REGISTER_BUFS) {
    LOGE("VamosEncoder %s: OP_REGISTER_BUFS ack failed", encoder_info.publish_name);
    teardown();
    return false;
  }

  stop_reader = false;
  reader_thread = std::thread(&VamosEncoder::reader_loop, this);
  session_ready = true;
  LOGW("VamosEncoder %s ready %dx%d -> %dx%d direct=%u ring=%zu",
       encoder_info.publish_name, in_width, in_height, out_width, out_height,
       reply.direct_import, ring_size);
  return true;
}

void VamosEncoder::teardown() {
  stop_reader = true;
  if (sock_fd >= 0) {
    shutdown(sock_fd, SHUT_RDWR);
  }
  if (reader_thread.joinable()) {
    reader_thread.join();
  }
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
      if (n == 0) return false;
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      len += static_cast<size_t>(n);
    }
    return true;
  };
  auto consume = [&](size_t n) {
    if (n < len) {
      memmove(buf, buf + n, len - n);
    }
    len -= n;
  };

  while (!stop_reader) {
    if (!ensure(sizeof(FrameHdr))) break;
    FrameHdr hdr = {};
    memcpy(&hdr, buf, sizeof(hdr));
    consume(sizeof(FrameHdr));

    if (hdr.opcode == OP_ENCODED_PACKET && hdr.len == sizeof(EncPacketNotice)) {
      if (!ensure(sizeof(EncPacketNotice))) break;
      EncPacketNotice pkt = {};
      memcpy(&pkt, buf, sizeof(pkt));
      consume(sizeof(EncPacketNotice));
      if (pkt.payload_offset + pkt.payload_len > ring_size ||
          pkt.header_offset + pkt.header_len > ring_size) {
        continue;
      }
      VisionIpcBufExtra extra = {pkt.frame_id, pkt.timestamp_sof, pkt.timestamp_eof};
      kj::ArrayPtr<capnp::byte> header_ptr(
          pkt.header_len > 0 ? reinterpret_cast<capnp::byte *>(ring_addr + pkt.header_offset) : nullptr,
          pkt.header_len);
      kj::ArrayPtr<capnp::byte> data_ptr(
          reinterpret_cast<capnp::byte *>(ring_addr + pkt.payload_offset),
          pkt.payload_len);
      publisher_publish(segment_num, counter++, extra, pkt.flags, header_ptr, data_ptr);
    } else if (hdr.opcode == OP_FLUSH_DONE) {
      size_t rem = hdr.len;
      while (rem > 0) {
        if (len > 0) {
          size_t drop = std::min(rem, len);
          consume(drop);
          rem -= drop;
        } else {
          uint8_t tmp[64];
          size_t chunk = std::min(rem, sizeof(tmp));
          if (!recv_exact(sock_fd, tmp, chunk)) goto done;
          rem -= chunk;
        }
      }
      {
        std::lock_guard lk(flush_lock);
        flush_done = true;
      }
      flush_cv.notify_all();
    } else if (hdr.opcode == OP_ERROR) {
      std::string err(hdr.len, '\0');
      size_t got = 0;
      if (len > 0) {
        size_t take = std::min(static_cast<size_t>(hdr.len), len);
        memcpy(err.data(), buf, take);
        consume(take);
        got += take;
      }
      if (got < hdr.len && !recv_exact(sock_fd, err.data() + got, hdr.len - got)) break;
      LOGE("VamosEncoder %s error: %s", encoder_info.publish_name, err.c_str());
      break;
    } else if (hdr.len > 0) {
      size_t rem = hdr.len;
      while (rem > 0) {
        if (len > 0) {
          size_t drop = std::min(rem, len);
          consume(drop);
          rem -= drop;
        } else {
          uint8_t tmp[64];
          size_t chunk = std::min(rem, sizeof(tmp));
          if (!recv_exact(sock_fd, tmp, chunk)) goto done;
          rem -= chunk;
        }
      }
    }
  }
done:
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
  uint8_t pkt[sizeof(FrameHdr) + 1];
  FrameHdr hdr = {1, OP_FLUSH, 0};
  memcpy(pkt, &hdr, sizeof(hdr));
  pkt[sizeof(hdr)] = 1;
  bool sent = false;
  {
    std::lock_guard lk(write_lock);
    sent = send_all(sock_fd, pkt, sizeof(pkt));
  }
  if (sent) {
    std::unique_lock lk(flush_lock);
    flush_cv.wait_for(lk, std::chrono::milliseconds(2500), [&] { return flush_done; });
  } else {
    teardown();
  }
}

void VamosEncoder::set_bitrate(int bitrate) {
  if (!session_ready || !constant_bitrate || bitrate <= 0) return;
  if (bitrate == current_bitrate) return;
  current_bitrate = bitrate;
  int32_t br = bitrate;
  FrameHdr hdr = {sizeof(br), OP_SET_BITRATE, 0};
  std::lock_guard lk(write_lock);
  send_all(sock_fd, &hdr, sizeof(hdr));
  send_all(sock_fd, &br, sizeof(br));
}

void VamosEncoder::request_keyframe() {
  if (!session_ready) return;
  FrameHdr hdr = {0, OP_FORCE_KEYFRAME, 0};
  std::lock_guard lk(write_lock);
  send_all(sock_fd, &hdr, sizeof(hdr));
}

int VamosEncoder::encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) {
  if (!is_open || !session_ready || buf == nullptr || extra == nullptr) return -1;
  EncFrameMeta meta = {
    extra->timestamp_sof,
    extra->timestamp_eof,
    extra->frame_id,
    static_cast<uint32_t>(buf->idx),
  };
  uint8_t pkt[sizeof(FrameHdr) + sizeof(EncFrameMeta)];
  FrameHdr hdr = {sizeof(meta), OP_ENCODE_FRAME, 0};
  memcpy(pkt, &hdr, sizeof(hdr));
  memcpy(pkt + sizeof(hdr), &meta, sizeof(meta));
  std::lock_guard lk(write_lock);
  if (!send_all(sock_fd, pkt, sizeof(pkt))) {
    return -1;
  }
  return counter;
}
