// Thin pandad transport backed by VamOS `mcud` (`/run/vamos/mcud.sock`).
// Implements PandaSpiHandle so pandad and panda.cc require zero protocol changes
// while VamOS owns SPI bus locking, Panda firmware, bootstub flashing, and safety policy.

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common/hardware/asius/vamos_ipc.h"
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

// Single-syscall coalesced send + single-syscall recv fast path with zero heap allocations.
bool rpc_raw(int fd, uint16_t op, struct iovec *payload_iov, int payload_cnt,
             size_t payload_len, const uint8_t **out_data, size_t *out_len) {
  static thread_local uint8_t rx_buf[sizeof(vamos_ipc::FrameHdr) + MAX_FRAME_BYTES];
  vamos_ipc::FrameHdr hdr = {static_cast<uint32_t>(payload_len), op, 0};
  struct iovec iov[4] = {{&hdr, sizeof(hdr)}};
  for (int i = 0; i < payload_cnt; ++i) iov[i + 1] = payload_iov[i];
  if (!vamos_ipc::send_iov_all(fd, iov, payload_cnt + 1)) return false;

  size_t got = 0, need = sizeof(vamos_ipc::FrameHdr);
  bool have_hdr = false;
  while (got < need) {
    ssize_t n = recv(fd, rx_buf + got, sizeof(rx_buf) - got, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(n);
    if (!have_hdr && got >= sizeof(vamos_ipc::FrameHdr)) {
      vamos_ipc::FrameHdr rhdr = {};
      memcpy(&rhdr, rx_buf, sizeof(rhdr));
      if (rhdr.len > MAX_FRAME_BYTES) return false;
      need = sizeof(vamos_ipc::FrameHdr) + rhdr.len;
      have_hdr = true;
    }
  }
  if (got != need) return false;
  *out_data = rx_buf + sizeof(vamos_ipc::FrameHdr);
  *out_len = need - sizeof(vamos_ipc::FrameHdr);
  return true;
}

int rpc_status(int &fd, uint16_t op, struct iovec *iov, int cnt, size_t len,
               unsigned char *out = nullptr, size_t out_cap = 0) {
  if (fd < 0) fd = vamos_ipc::connect_unix(MCUD_SOCK);
  if (fd < 0) return -1;
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  if (!rpc_raw(fd, op, iov, cnt, len, &resp, &resp_len) || resp_len < 4) {
    close(fd);
    fd = -1;
    return -1;
  }
  int32_t rc = -1;
  memcpy(&rc, resp, 4);
  if (rc > 0 && out != nullptr) {
    size_t n = std::min({static_cast<size_t>(rc), out_cap, resp_len - 4});
    memcpy(out, resp + 4, n);
    return static_cast<int>(n);
  }
  return rc;
}

}  // namespace

PandaSpiHandle::PandaSpiHandle(std::string serial) {
  spi_fd = vamos_ipc::connect_unix(MCUD_SOCK);
  if (spi_fd < 0) throw std::runtime_error("Error connecting to panda via mcud");
  const uint8_t *resp = nullptr;
  size_t resp_len = 0;
  // Reply: [ver:u16][hw_type:u8][uid:12B][health_ver:u32][can_ver:u32][fw_ver...]
  if (!rpc_raw(spi_fd, OP_HELLO, nullptr, 0, 0, &resp, &resp_len) || resp_len < 23) {
    cleanup();
    throw std::runtime_error("Error reading mcud hello");
  }
  char hex[25];
  for (int i = 0; i < 12; ++i) snprintf(hex + 2 * i, 3, "%02x", resp[3 + i]);
  hw_serial = hex;
  if (!serial.empty() && serial != hw_serial) {
    cleanup();
    throw std::runtime_error("Error connecting to panda: serial mismatch");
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
  struct __attribute__((packed)) { uint8_t req; uint16_t p1, p2; uint32_t tmo; } msg = {request, param1, param2, timeout};
  struct iovec iov = {&msg, sizeof(msg)};
  return rpc_status(spi_fd, OP_CONTROL_WRITE, &iov, 1, sizeof(msg));
}

int PandaSpiHandle::control_read(uint8_t request, uint16_t param1, uint16_t param2, unsigned char *data, uint16_t length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  struct __attribute__((packed)) { uint8_t req; uint16_t p1, p2, len; uint32_t tmo; } msg = {request, param1, param2, length, timeout};
  struct iovec iov = {&msg, sizeof(msg)};
  return rpc_status(spi_fd, OP_CONTROL_READ, &iov, 1, sizeof(msg), data, length);
}

int PandaSpiHandle::bulk_write(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (length < 0) return -1;
  struct __attribute__((packed)) { uint8_t ep; uint32_t tmo; } prefix = {endpoint, timeout};
  struct iovec iov[2] = {{&prefix, sizeof(prefix)}, {data, static_cast<size_t>(length)}};
  int cnt = (length > 0 && data != nullptr) ? 2 : 1;
  return rpc_status(spi_fd, OP_BULK_WRITE, iov, cnt, sizeof(prefix) + (cnt == 2 ? static_cast<size_t>(length) : 0));
}

int PandaSpiHandle::bulk_read(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (length < 0) return -1;
  struct __attribute__((packed)) { uint8_t ep; uint16_t max_len; uint32_t tmo; } msg = {
    endpoint, static_cast<uint16_t>(std::min(length, 65535)), timeout,
  };
  struct iovec iov = {&msg, sizeof(msg)};
  return rpc_status(spi_fd, OP_BULK_READ, &iov, 1, sizeof(msg), data, static_cast<size_t>(length));
}

std::vector<std::string> PandaSpiHandle::list() {
  // mcud starts in parallel with stack at boot and may take ~1-20 s to wake
  // Panda or flash bundled firmware before binding /run/vamos/mcud.sock.
  while (ExitHandler::signal.load() == 0) {
    try {
      return {PandaSpiHandle("").hw_serial};
    } catch (std::exception &) {
      util::sleep_for(100);
    }
  }
  return {};
}
