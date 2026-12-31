#pragma once

#include <algorithm>
#include <fstream>
#include <map>
#include <string>

#include "common/hardware/base.h"
#include "common/util.h"

class HardwareAsius : public HardwareNone {
public:
  static std::string get_name() { return "v0"; }

  static cereal::InitData::DeviceType get_device_type() {
    return cereal::InitData::DeviceType::V0;
  }

  static void set_ir_power(int percent) {
    // get_ir_power applies the automatic limit before the safety checks.
    static int last_brightness = -1;
    const int brightness = std::clamp(percent, 0, 100);
    if (brightness == 0 && last_brightness == 0) {
      return;
    }
    for (int camera : {2, 3}) {
      std::ofstream("/sys/class/leds/asius:cam" + std::to_string(camera) + ":ir/brightness") << brightness << "\n";
    }
    last_brightness = brightness;
  }

  static int get_ir_power(int automatic) {
    // Automatic exposure uses at most 150 mA of the controller's 185 mA full scale
    // (81%, 300 mA total across CAM2 and CAM3, within the 0.5 A per-board CN1 budget).
    return std::clamp(automatic, 0, 100) * 150 / 185;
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
