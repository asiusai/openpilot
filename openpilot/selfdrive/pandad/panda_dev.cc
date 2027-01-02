// Direct Linux kernel MFD transport backed by `/dev/panda0` (`asius-panda-spi`).
// Hot-updates Panda's MPU-sandboxed `opendbc/safety` module (`safety.bin`) via
// PANDA_IOC_UPDATE_SAFETY (kernel skips flash when SHA-256 already matches).

#include <fcntl.h>
#include <linux/asius-panda.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/swaglog.h"
#include "common/util.h"
#include "selfdrive/pandad/panda_comms.h"

namespace {

constexpr const char *PANDA_DEV_PATH = "/dev/panda0";

int ioctl_retry(int fd, unsigned long req, void *arg) {
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r < 0 && errno == EINTR);
  return r;
}

std::string format_uid(const __u8 uid[12]) {
  char hex[25];
  for (int i = 0; i < 12; ++i) snprintf(hex + 2 * i, 3, "%02x", uid[i]);
  return hex;
}

std::string find_safety_bin_path() {
  char exe[512] = {};
  ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n > 0) {
    std::string dir(exe, static_cast<size_t>(n));
    if (auto slash = dir.rfind('/'); slash != std::string::npos) {
      std::string cand = dir.substr(0, slash + 1) + "safety.bin";
      if (access(cand.c_str(), R_OK) == 0) return cand;
    }
  }
  for (const char *p : {"safety.bin", "openpilot/selfdrive/pandad/safety.bin"}) {
    if (access(p, R_OK) == 0) return p;
  }
  return {};
}

void sync_safety_module(int fd) {
  std::string path = find_safety_bin_path();
  if (path.empty()) return;

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return;
  auto sz = f.tellg();
  if (sz < 64 || sz > PANDA_SAFETY_MAX_BYTES) return;
  std::vector<uint8_t> img(static_cast<size_t>(sz));
  f.seekg(0);
  if (!f.read(reinterpret_cast<char *>(img.data()), sz)) return;

  panda_ioc_safety_update upd = {};
  upd.length = static_cast<__u32>(img.size());
  upd.data_ptr = reinterpret_cast<__u64>(img.data());
  if (ioctl_retry(fd, PANDA_IOC_UPDATE_SAFETY, &upd) < 0 || upd.result != 0) {
    LOGE("Panda safety.bin sync failed (%s, errno=%d, result=%u)", path.c_str(), errno, upd.result);
  }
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
  hw_serial = format_uid(hello.uid);
  if (!serial.empty() && serial != hw_serial) {
    cleanup();
    throw std::runtime_error("Error connecting to panda: serial mismatch");
  }
  sync_safety_module(spi_fd);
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
  panda_ioc_control req = {.request = request, .param1 = param1, .param2 = param2, .timeout_ms = timeout};
  return ioctl_retry(spi_fd, PANDA_IOC_CONTROL_WRITE, &req) < 0 ? -1 : req.ret;
}

int PandaSpiHandle::control_read(uint8_t request, uint16_t param1, uint16_t param2, unsigned char *data, uint16_t length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0) return -1;
  panda_ioc_control req = {
    .request = request, .param1 = param1, .param2 = param2,
    .length = length, .timeout_ms = timeout, .data_ptr = reinterpret_cast<__u64>(data),
  };
  return ioctl_retry(spi_fd, PANDA_IOC_CONTROL_READ, &req) < 0 ? -1 : req.ret;
}

int PandaSpiHandle::bulk_write(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0 || length < 0) return -1;
  panda_ioc_bulk req = {
    .endpoint = endpoint, .length = static_cast<__u32>(length),
    .timeout_ms = timeout, .data_ptr = reinterpret_cast<__u64>(data),
  };
  return ioctl_retry(spi_fd, PANDA_IOC_BULK_WRITE, &req) < 0 ? -1 : req.ret;
}

int PandaSpiHandle::bulk_read(unsigned char endpoint, unsigned char *data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (spi_fd < 0 || length < 0) return -1;
  panda_ioc_bulk req = {
    .endpoint = endpoint, .length = static_cast<__u32>(length),
    .timeout_ms = timeout, .data_ptr = reinterpret_cast<__u64>(data),
  };
  return ioctl_retry(spi_fd, PANDA_IOC_BULK_READ, &req) < 0 ? -1 : req.ret;
}

std::vector<std::string> PandaSpiHandle::list() {
  // Wait for asius-panda-spi driver / panda-sync on boot if Panda is reflashing.
  while (ExitHandler::signal.load() == 0) {
    if (int fd = open(PANDA_DEV_PATH, O_RDWR | O_CLOEXEC); fd >= 0) {
      panda_ioc_hello hello = {};
      int rc = ioctl_retry(fd, PANDA_IOC_HELLO, &hello);
      close(fd);
      if (rc == 0) return {format_uid(hello.uid)};
    }
    util::sleep_for(100);
  }
  return {};
}
