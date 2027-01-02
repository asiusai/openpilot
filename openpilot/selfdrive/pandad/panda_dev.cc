// Direct Linux kernel MFD transport backed by `/dev/panda0` (`asius-panda-spi`).
// Replaces userspace `mcud` socket RPCs with single-ioctl kernel SPI transfers and
// hot-updates Panda's MPU-sandboxed `opendbc/safety` module (`safety.bin`) on mismatch.

#include <fcntl.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/swaglog.h"
#include "common/util.h"
#include "selfdrive/pandad/panda_comms.h"

namespace {

constexpr const char *PANDA_DEV_PATH = "/dev/panda0";

// Matches kernel <uapi/linux/asius-panda.h>
struct panda_ioc_hello {
  __u32 abi_version;
  __u8 hw_type;
  __u8 safety_slot;
  __u8 safety_flags;
  __u8 safety_fault_count;
  __u8 uid[12];
  __u32 health_ver;
  __u32 can_ver;
  __u32 safety_generation;
  __u8 safety_sha256[32];
  char fw_version[64];
};

struct panda_ioc_control {
  __u8 request;
  __u8 pad;
  __u16 param1;
  __u16 param2;
  __u16 length;
  __u32 timeout_ms;
  __s32 ret;
  __u64 data_ptr;
};

struct panda_ioc_bulk {
  __u8 endpoint;
  __u8 pad[3];
  __u32 length;
  __u32 timeout_ms;
  __s32 ret;
  __u64 data_ptr;
};

struct panda_ioc_safety_update {
  __u32 length;
  __u32 result;
  __u64 data_ptr;
};

constexpr unsigned long PANDA_IOC_HELLO = _IOR('P', 1, struct panda_ioc_hello);
constexpr unsigned long PANDA_IOC_CONTROL_WRITE = _IOWR('P', 2, struct panda_ioc_control);
constexpr unsigned long PANDA_IOC_CONTROL_READ = _IOWR('P', 3, struct panda_ioc_control);
constexpr unsigned long PANDA_IOC_BULK_WRITE = _IOWR('P', 4, struct panda_ioc_bulk);
constexpr unsigned long PANDA_IOC_BULK_READ = _IOWR('P', 5, struct panda_ioc_bulk);
constexpr unsigned long PANDA_IOC_UPDATE_SAFETY = _IOWR('P', 6, struct panda_ioc_safety_update);

constexpr uint8_t PANDA_SAFETY_INFO_LOADED = (1U << 0);
constexpr uint8_t PANDA_SAFETY_INFO_FAULTED = (1U << 1);

// Compact self-contained SHA-256 (avoids linking OpenSSL into pandad).
std::array<uint8_t, 32> sha256_bytes(const uint8_t *data, size_t len) {
  static constexpr uint32_t K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
  };
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); };
  uint32_t st[8] = {
    0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
  };
  auto block = [&](const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
             (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b0 = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b0) ^ (a & c) ^ (b0 & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = b0; b0 = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b0; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
  };
  uint8_t tail[64] = {};
  size_t full = len & ~size_t(63);
  for (size_t off = 0; off < full; off += 64) block(data + off);
  size_t rem = len - full;
  memcpy(tail, data + full, rem);
  tail[rem++] = 0x80;
  if (rem > 56) {
    memset(tail + rem, 0, 64 - rem);
    block(tail);
    rem = 0;
  }
  memset(tail + rem, 0, 56 - rem);
  uint64_t bits = uint64_t(len) * 8ULL;
  for (int i = 0; i < 8; ++i) tail[56 + i] = uint8_t(bits >> (56 - i * 8));
  block(tail);
  std::array<uint8_t, 32> out{};
  for (int i = 0; i < 8; ++i) {
    out[i * 4] = uint8_t(st[i] >> 24);
    out[i * 4 + 1] = uint8_t(st[i] >> 16);
    out[i * 4 + 2] = uint8_t(st[i] >> 8);
    out[i * 4 + 3] = uint8_t(st[i]);
  }
  return out;
}

std::string find_safety_bin_path() {
  char exe[512] = {};
  ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n > 0) {
    std::string dir(exe, static_cast<size_t>(n));
    auto slash = dir.rfind('/');
    if (slash != std::string::npos) {
      std::string cand = dir.substr(0, slash + 1) + "safety.bin";
      if (access(cand.c_str(), R_OK) == 0) return cand;
    }
  }
  for (const char *p : {"safety.bin", "openpilot/selfdrive/pandad/safety.bin"}) {
    if (access(p, R_OK) == 0) return p;
  }
  return {};
}

void sync_safety_module(int fd, const panda_ioc_hello &hello) {
  std::string path = find_safety_bin_path();
  if (path.empty()) return;

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return;
  auto sz = f.tellg();
  if (sz < 64 || sz > 57344) return;
  std::vector<uint8_t> img(static_cast<size_t>(sz));
  f.seekg(0);
  if (!f.read(reinterpret_cast<char *>(img.data()), sz)) return;

  auto want_sha = sha256_bytes(img.data(), img.size());
  bool loaded = (hello.safety_flags & PANDA_SAFETY_INFO_LOADED) != 0;
  bool faulted = (hello.safety_flags & PANDA_SAFETY_INFO_FAULTED) != 0;
  if (loaded && !faulted && memcmp(hello.safety_sha256, want_sha.data(), 32) == 0) {
    return;
  }

  LOGW("Updating Panda safety.bin (%zu bytes from %s)", img.size(), path.c_str());
  panda_ioc_safety_update upd = {};
  upd.length = static_cast<__u32>(img.size());
  upd.data_ptr = reinterpret_cast<__u64>(img.data());
  if (ioctl(fd, PANDA_IOC_UPDATE_SAFETY, &upd) < 0 || upd.result != 0) {
    LOGE("Panda safety.bin hot-update failed (errno=%d, result=%u)", errno, upd.result);
  } else {
    LOGW("Panda safety.bin hot-updated cleanly without reset");
  }
}

int ioctl_retry(int fd, unsigned long req, void *arg) {
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r < 0 && errno == EINTR);
  return r;
}

}  // namespace

PandaSpiHandle::PandaSpiHandle(std::string serial) {
  spi_fd = open(PANDA_DEV_PATH, O_RDWR | O_CLOEXEC);
  if (spi_fd < 0) throw std::runtime_error("Error opening /dev/panda0");

  panda_ioc_hello hello = {};
  if (ioctl_retry(spi_fd, PANDA_IOC_HELLO, &hello) < 0) {
    cleanup();
    throw std::runtime_error("Error reading /dev/panda0 hello");
  }
  char hex[25];
  for (int i = 0; i < 12; ++i) snprintf(hex + 2 * i, 3, "%02x", hello.uid[i]);
  hw_serial = hex;
  if (!serial.empty() && serial != hw_serial) {
    cleanup();
    throw std::runtime_error("Error connecting to panda: serial mismatch");
  }
  sync_safety_module(spi_fd, hello);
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
  if (spi_fd < 0) return -1;
  panda_ioc_control req = {};
  req.request = request;
  req.param1 = param1;
  req.param2 = param2;
  req.timeout_ms = timeout;
  if (ioctl_retry(spi_fd, PANDA_IOC_CONTROL_WRITE, &req) < 0) return -1;
  return req.ret;
}

int PandaSpiHandle::control_read(uint8_t request, uint16_t param1, uint16_t param2, unsigned char *data, uint16_t length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) return -1;
  panda_ioc_control req = {};
  req.request = request;
  req.param1 = param1;
  req.param2 = param2;
  req.length = length;
  req.timeout_ms = timeout;
  req.data_ptr = reinterpret_cast<__u64>(data);
  if (ioctl_retry(spi_fd, PANDA_IOC_CONTROL_READ, &req) < 0) return -1;
  return req.ret;
}

int PandaSpiHandle::bulk_write(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0 || length < 0) return -1;
  panda_ioc_bulk req = {};
  req.endpoint = endpoint;
  req.length = static_cast<__u32>(length);
  req.timeout_ms = timeout;
  req.data_ptr = reinterpret_cast<__u64>(data);
  if (ioctl_retry(spi_fd, PANDA_IOC_BULK_WRITE, &req) < 0) return -1;
  return req.ret;
}

int PandaSpiHandle::bulk_read(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0 || length < 0) return -1;
  panda_ioc_bulk req = {};
  req.endpoint = endpoint;
  req.length = static_cast<__u32>(length);
  req.timeout_ms = timeout;
  req.data_ptr = reinterpret_cast<__u64>(data);
  if (ioctl_retry(spi_fd, PANDA_IOC_BULK_READ, &req) < 0) return -1;
  return req.ret;
}

std::vector<std::string> PandaSpiHandle::list() {
  // Wait for asius-panda-spi driver / panda-sync on boot if Panda is reflashing.
  while (ExitHandler::signal.load() == 0) {
    int fd = open(PANDA_DEV_PATH, O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
      panda_ioc_hello hello = {};
      int rc = ioctl_retry(fd, PANDA_IOC_HELLO, &hello);
      close(fd);
      if (rc == 0) {
        char hex[25];
        for (int i = 0; i < 12; ++i) snprintf(hex + 2 * i, 3, "%02x", hello.uid[i]);
        return {std::string(hex)};
      }
    }
    util::sleep_for(100);
  }
  return {};
}
