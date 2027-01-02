#pragma once

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "common/hardware/base.h"
#include "common/util.h"

namespace asius_hw {

constexpr const char *LIGHTD_SOCK = "/run/vamos/lightd.sock";
constexpr uint16_t LIGHTD_OP_SET_IR = 0x0002;
constexpr uint16_t LIGHTD_FLAG_RELEASE_ON_CLOSE = 0x0001;

class IrLightdClient {
public:
  ~IrLightdClient() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      target_pct_ = 0;
    }
    cv_.notify_all();
    if (keepalive_.joinable()) {
      keepalive_.join();
    }
    send_ir(0);
    close_sock();
  }

  void set_ir_percent(int percent) {
    // 0..100% maps linearly to 0..81% of 185 mA full scale (max 150 mA/board).
    // lightd also enforces the 81% ceiling, CN1 0.5 A budget, and 1 s stale timeout.
    const uint8_t pct = static_cast<uint8_t>(std::clamp(percent, 0, 100) * 150 / 185);
    bool changed = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (pct != target_pct_ || !initialized_) {
        target_pct_ = pct;
        initialized_ = true;
        changed = true;
      }
      if (pct > 0 && !keepalive_.joinable() && !stop_) {
        keepalive_ = std::thread([this]() { keepalive_loop(); });
      }
    }
    if (changed) {
      std::lock_guard<std::mutex> sk(sock_mu_);
      send_ir(pct);
      cv_.notify_all();
    }
  }

private:
  bool connect_sock() {
    if (fd_ >= 0) {
      return true;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      return false;
    }
    struct timeval tv = {0, 100000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, LIGHTD_SOCK, sizeof(addr.sun_path) - 1);
    if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
      close(fd);
      return false;
    }
    fd_ = fd;
    return true;
  }

  void close_sock() {
    if (fd_ >= 0) {
      close(fd_);
      fd_ = -1;
    }
  }

  void send_ir(uint8_t pct) {
    struct __attribute__((packed)) Req {
      uint32_t len;
      uint16_t op;
      uint16_t flags;
      uint8_t val;
    } req = {1, LIGHTD_OP_SET_IR, LIGHTD_FLAG_RELEASE_ON_CLOSE, pct};

    for (int attempt = 0; attempt < 2; ++attempt) {
      if (!connect_sock()) {
        return;
      }
      if (send(fd_, &req, sizeof(req), MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof(req))) {
        uint8_t reply[9];
        if (recv(fd_, reply, sizeof(reply), MSG_WAITALL) == static_cast<ssize_t>(sizeof(reply))) {
          return;
        }
      }
      close_sock();
    }
  }

  void keepalive_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      if (target_pct_ == 0) {
        cv_.wait(lk, [this]() { return stop_ || target_pct_ > 0; });
        continue;
      }
      cv_.wait_for(lk, std::chrono::milliseconds(400), [this]() { return stop_ || target_pct_ == 0; });
      if (stop_ || target_pct_ == 0) {
        continue;
      }
      const uint8_t pct = target_pct_;
      lk.unlock();
      {
        std::lock_guard<std::mutex> sk(sock_mu_);
        send_ir(pct);
      }
      lk.lock();
    }
  }

  std::mutex mu_;
  std::mutex sock_mu_;
  std::condition_variable cv_;
  std::thread keepalive_;
  int fd_ = -1;
  uint8_t target_pct_ = 0;
  bool initialized_ = false;
  bool stop_ = false;
};

}  // namespace asius_hw

class HardwareAsius : public HardwareNone {
public:
  static std::string get_name() { return "v0"; }

  static cereal::InitData::DeviceType get_device_type() {
    return cereal::InitData::DeviceType::V0;
  }

  static void set_ir_power(int percent) {
    static asius_hw::IrLightdClient client;
    client.set_ir_percent(percent);
  }

  static std::map<std::string, std::string> get_init_logs(bool = false) {
    std::map<std::string, std::string> logs = {
      {"/BUILD", util::read_file("/BUILD")},
      {"lsblk", util::check_output("lsblk -o NAME,SIZE,STATE,VENDOR,MODEL,REV,SERIAL")},
    };

    const std::string cmdline = util::read_file("/proc/cmdline");
    constexpr char slot_key[] = "vamos.slot=";
    const size_t slot_start = cmdline.find(slot_key);
    if (slot_start != std::string::npos) {
      const size_t value_start = slot_start + sizeof(slot_key) - 1;
      const size_t value_end = cmdline.find(' ', value_start);
      logs["boot slot"] = cmdline.substr(value_start, value_end - value_start);
    }

    return logs;
  }
};
