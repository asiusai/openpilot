#pragma once

#include <cstdlib>

#include "common/hardware/hw.h"

namespace asius {

inline bool is_v0() {
  return Hardware::get_device_type() == cereal::InitData::DeviceType::V0;
}

template <typename Settings>
inline Settings main_encoder_settings(int in_width, cereal::EncodeIndex::Type encode_type) {
  // Venus VBR records 25% above the target. Constant bitrate holds the comma file size.
  if (in_width <= 1344) {
    return Settings{.encode_type = encode_type, .bitrate = 5'000'000, .gop_size = 20, .constant_bitrate = true};
  }
  return Settings{.encode_type = encode_type, .bitrate = 10'000'000, .gop_size = 30, .constant_bitrate = true};
}

template <typename Settings>
inline Settings qcam_encoder_settings() {
  return Settings{.encode_type = cereal::EncodeIndex::Type::FULL_H_E_V_C, .bitrate = 256'000, .gop_size = 40, .constant_bitrate = true};
}

template <typename Settings>
inline Settings stream_encoder_settings() {
  const char *env = getenv("STREAM_BITRATE");
  int parsed = env ? atoi(env) : 0;
  return Settings{
    .encode_type = cereal::EncodeIndex::Type::QCAMERA_H264,
    .bitrate = parsed > 0 ? parsed : 1'500'000,
    .gop_size = 20,
    .constant_bitrate = true,
  };
}

inline int qcam_width() { return is_v0() ? 672 : 526; }
inline int qcam_height() { return is_v0() ? 380 : 330; }

}  // namespace asius
