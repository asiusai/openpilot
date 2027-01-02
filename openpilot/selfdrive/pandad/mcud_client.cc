// Thin pandad transport backed by VamOS `mcud` (`/run/vamos/mcud.sock`).
// Implements PandaSpiHandle so pandad and panda.cc require zero protocol changes
// while VamOS owns SPI bus locking, Panda firmware, bootstub flashing, and safety policy.

#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "common/swaglog.h"
#include "common/util.h"
#include "selfdrive/pandad/panda_comms.h"

namespace {

constexpr const char *MCUD_SOCK = "/run/vamos/mcud.sock";
constexpr uint16_t OP_HELLO = 0x0001;
constexpr uint16_t OP_CONTROL_WRITE = 0x0002;
constexpr uint16_t OP_CONTROL_READ = 0x0003;
constexpr uint16_t OP_BULK_WRITE = 0x0004;
constexpr uint16_t OP_BULK_READ = 0x0005;
constexpr size_t MAX_FRAME_BYTES = 65536;

struct __attribute__((packed)) FrameHdr {
  uint32_t len;
  uint16_t opcode;
  uint16_t flags;
};
static_assert(sizeof(FrameHdr) == 8);

bool send_iov_all(int fd, struct iovec *iov, int iovcnt) {
  int idx = 0;
  while (idx < iovcnt) {
    if (iov[idx].iov_len == 0) {
      ++idx;
      continue;
    }
    struct msghdr msg = {};
    msg.msg_iov = &iov[idx];
    msg.msg_iovlen = static_cast<size_t>(iovcnt - idx);
    ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
    if (n > 0) {
      size_t rem = static_cast<size_t>(n);
      while (idx < iovcnt && rem >= iov[idx].iov_len) {
        rem -= iov[idx].iov_len;
        ++idx;
      }
      if (idx < iovcnt && rem > 0) {
        iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
        iov[idx].iov_len -= rem;
      }
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

// Single-syscall coalesced send + single-syscall recv fast path with zero heap allocations.
bool rpc_call_iov(int fd, uint16_t op, struct iovec *payload_iov, int payload_cnt,
                  size_t payload_len, const uint8_t **out_data, size_t *out_len) {
  static thread_local uint8_t rx_buf[sizeof(FrameHdr) + MAX_FRAME_BYTES];
  FrameHdr hdr = {static_cast<uint32_t>(payload_len), op, 0};
  struct iovec iov[4];
  iov[0] = {&hdr, sizeof(hdr)};
  for (int i = 0; i < payload_cnt; ++i) {
    iov[i + 1] = payload_iov[i];
  }
  if (!send_iov_all(fd, iov, payload_cnt + 1)) return false;

  size_t got = 0;
  size_t need = sizeof(FrameHdr);
  bool have_hdr = false;
  while (got < need) {
    ssize_t n = recv(fd, rx_buf + got, sizeof(rx_buf) - got, 0);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(n);
    if (!have_hdr && got >= sizeof(FrameHdr)) {
      FrameHdr rhdr = {};
      memcpy(&rhdr, rx_buf, sizeof(rhdr));
      if (rhdr.len > MAX_FRAME_BYTES) return false;
      need = sizeof(FrameHdr) + rhdr.len;
      have_hdr = true;
    }
  }
  if (got != need) return false;
  *out_data = rx_buf + sizeof(FrameHdr);
  *out_len = need - sizeof(FrameHdr);
  return true;
}

bool rpc_call(int fd, uint16_t op, const void *req, size_t req_len,
              const uint8_t **out_data, size_t *out_len) {
  if (req_len == 0) {
    return rpc_call_iov(fd, op, nullptr, 0, 0, out_data, out_len);
  }
  struct iovec iov = {const_cast<void *>(req), req_len};
  return rpc_call_iov(fd, op, &iov, 1, req_len, out_data, out_len);
}

int connect_mcud() {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return -1;
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, MCUD_SOCK, sizeof(addr.sun_path) - 1);
  if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

}  // namespace

PandaSpiHandle::PandaSpiHandle(std::string serial) {
  spi_fd = connect_mcud();
  if (spi_fd < 0) {
    throw std::runtime_error("Error connecting to panda via mcud");
  }
  try {
    const uint8_t *resp = nullptr;
    size_t resp_len = 0;
    if (!rpc_call(spi_fd, OP_HELLO, nullptr, 0, &resp, &resp_len) || resp_len < 23) {
      throw std::runtime_error("Error reading mcud hello");
    }
    // Reply: [ver:u16][hw_type:u8][uid:12B][health_ver:u32][can_ver:u32][fw_ver...]
    std::stringstream ss;
    for (int i = 0; i < 12; ++i) {
      ss << std::hex << std::setw(2) << std::setfill('0') << int(resp[3 + i]);
    }
    hw_serial = ss.str();
    if (!serial.empty() && serial != hw_serial) {
      throw std::runtime_error("Error connecting to panda: serial mismatch");
    }
  } catch (...) {
    cleanup();
    throw;
  }
}

PandaSpiHandle::~PandaSpiHandle() {
  std::lock_guard lk(hw_lock);
  cleanup();
}

void PandaSpiHandle::cleanup() {
  if (spi_fd != -1) {
    close(spi_fd);
    spi_fd = -1;
  }
}

int PandaSpiHandle::control_write(uint8_t request, uint16_t param1, uint16_t param2, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) spi_fd = connect_mcud();
  if (spi_fd < 0) return -1;
  uint8_t req[9];
  req[0] = request;
  memcpy(req + 1, &param1, 2);
  memcpy(req + 3, &param2, 2);
  uint32_t tmo = timeout;
  memcpy(req + 5, &tmo, 4);
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  if (!rpc_call(spi_fd, OP_CONTROL_WRITE, req, sizeof(req), &resp, &resp_len) || resp_len < 4) {
    cleanup();
    return -1;
  }
  int32_t rc = -1;
  memcpy(&rc, resp, 4);
  return rc;
}

int PandaSpiHandle::control_read(uint8_t request, uint16_t param1, uint16_t param2, unsigned char *data, uint16_t length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) spi_fd = connect_mcud();
  if (spi_fd < 0) return -1;
  uint8_t req[11];
  req[0] = request;
  memcpy(req + 1, &param1, 2);
  memcpy(req + 3, &param2, 2);
  memcpy(req + 5, &length, 2);
  uint32_t tmo = timeout;
  memcpy(req + 7, &tmo, 4);
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  if (!rpc_call(spi_fd, OP_CONTROL_READ, req, sizeof(req), &resp, &resp_len) || resp_len < 4) {
    cleanup();
    return -1;
  }
  int32_t rc = -1;
  memcpy(&rc, resp, 4);
  if (rc > 0 && data != nullptr) {
    size_t copy_n = std::min(static_cast<size_t>(rc), std::min(static_cast<size_t>(length), resp_len - 4));
    memcpy(data, resp + 4, copy_n);
    return static_cast<int>(copy_n);
  }
  return rc;
}

int PandaSpiHandle::bulk_write(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) spi_fd = connect_mcud();
  if (spi_fd < 0 || length < 0) return -1;
  uint8_t prefix[5];
  prefix[0] = endpoint;
  uint32_t tmo = timeout;
  memcpy(prefix + 1, &tmo, 4);
  struct iovec iov[2];
  iov[0] = {prefix, sizeof(prefix)};
  int cnt = 1;
  size_t total = sizeof(prefix);
  if (length > 0 && data != nullptr) {
    iov[1] = {data, static_cast<size_t>(length)};
    cnt = 2;
    total += static_cast<size_t>(length);
  }
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  if (!rpc_call_iov(spi_fd, OP_BULK_WRITE, iov, cnt, total, &resp, &resp_len) || resp_len < 4) {
    cleanup();
    return -1;
  }
  int32_t rc = -1;
  memcpy(&rc, resp, 4);
  return rc;
}

int PandaSpiHandle::bulk_read(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) spi_fd = connect_mcud();
  if (spi_fd < 0 || length < 0) return -1;
  uint8_t req[7];
  req[0] = endpoint;
  uint16_t max_len = static_cast<uint16_t>(std::min(length, 65535));
  memcpy(req + 1, &max_len, 2);
  uint32_t tmo = timeout;
  memcpy(req + 3, &tmo, 4);
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  if (!rpc_call(spi_fd, OP_BULK_READ, req, sizeof(req), &resp, &resp_len) || resp_len < 4) {
    cleanup();
    return -1;
  }
  int32_t rc = -1;
  memcpy(&rc, resp, 4);
  if (rc > 0 && data != nullptr) {
    size_t copy_n = std::min(static_cast<size_t>(rc), std::min(static_cast<size_t>(length), resp_len - 4));
    memcpy(data, resp + 4, copy_n);
    return static_cast<int>(copy_n);
  }
  return rc;
}

std::vector<std::string> PandaSpiHandle::list() {
  // mcud starts in parallel with stack at boot and may take ~1-20 s to wake
  // Panda or flash bundled firmware before binding /run/vamos/mcud.sock.
  while (ExitHandler::signal.load() == 0) {
    try {
      PandaSpiHandle h("");
      return {h.hw_serial};
    } catch (std::exception &) {
      util::sleep_for(100);
    }
  }
  return {};
}
