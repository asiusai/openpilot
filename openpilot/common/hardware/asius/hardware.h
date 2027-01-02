#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "common/hardware/base.h"
#include "common/util.h"

namespace asius_hw {

constexpr const char *IR_LED_PATHS[2] = {
  "/sys/class/leds/asius:cam2:ir/brightness",
  "/sys/class/leds/asius:cam3:ir/brightness",
};

class IrSysfsClient {
public:
  ~IrSysfsClient() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      target_pct_ = 0;
    }
    cv_.notify_all();
    if (keepalive_.joinable()) keepalive_.join();
    write_ir(0);
    close_fds();
  }

  void set_ir_percent(int percent) {
    // 0..100% maps linearly to 0..81% of 185 mA full scale (max 150 mA/board).
    // Kernel leds-aw21024 also enforces the 81% ceiling and 1 s eye-safety watchdog.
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
      std::lock_guard<std::mutex> fk(fd_mu_);
      write_ir(pct);
      cv_.notify_all();
    }
  }

private:
  void close_fds() {
    for (int &fd : fds_) {
      if (fd >= 0) {
        close(fd);
        fd = -1;
      }
    }
  }

  void write_ir(uint8_t pct) {
    char buf[8];
    int len = snprintf(buf, sizeof(buf), "%u\n", static_cast<unsigned>(pct));
    for (int i = 0; i < 2; ++i) {
      if (fds_[i] < 0) {
        fds_[i] = open(IR_LED_PATHS[i], O_WRONLY | O_CLOEXEC);
      }
      if (fds_[i] >= 0) {
        if (pwrite(fds_[i], buf, len, 0) != len) {
          close(fds_[i]);
          fds_[i] = -1;
        }
      }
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
      if (stop_ || target_pct_ == 0) continue;
      const uint8_t pct = target_pct_;
      lk.unlock();
      {
        std::lock_guard<std::mutex> fk(fd_mu_);
        write_ir(pct);
      }
      lk.lock();
    }
  }

  std::mutex mu_;
  std::mutex fd_mu_;
  std::condition_variable cv_;
  std::thread keepalive_;
  int fds_[2] = {-1, -1};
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
    static asius_hw::IrSysfsClient client;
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
