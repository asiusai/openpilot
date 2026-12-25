#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "common/util.h"
#include "system/camerad/sensors/sensor.h"

// Sensor exposure policy for the Asius mainline camera backend.
class AutoExposure {
public:
  int exposure_time = 5;
  bool dc_gain_enabled = false;
  int dc_gain_weight = 0;
  int gain_idx = 0;
  float cur_ev[3] = {};
  float measured_grey_fraction = 0;
  float target_grey_fraction = 0.125;

  void init(const SensorInfo *s, int camera, int initial_exposure) {
    sensor = s;
    camera_num = camera;
    exposure_time = initial_exposure;
    dc_gain_weight = sensor->dc_gain_min_weight;
    gain_idx = sensor->analog_gain_rec_idx;
    cur_ev[0] = cur_ev[1] = cur_ev[2] = get_gain_factor() * sensor->sensor_analog_gains[gain_idx] * exposure_time;
  }

  float get_gain_factor() const {
    return (1 + dc_gain_weight * (sensor->dc_gain_factor-1) / sensor->dc_gain_max_weight);
  }

  void update(float grey_frac, uint32_t frame_id);

private:
  const SensorInfo *sensor = nullptr;
  int camera_num = 0;
};

inline void AutoExposure::update(float grey_frac, uint32_t frame_id) {
  constexpr double target_grey_minimums[] = {0.1, 0.1, 0.125}; // wide, road, driver

  const float dt = 0.05;

  const float ts_grey = 10.0;
  const float ts_ev = 0.05;

  const float k_grey = (dt / ts_grey) / (1.0 + dt / ts_grey);
  const float k_ev = (dt / ts_ev) / (1.0 + dt / ts_ev);

  // It takes 3 frames for the commanded exposure settings to take effect. The first frame is already started by the time
  // we reach this function, the other 2 are due to the register buffering in the sensor.
  // Therefore we use the target EV from 3 frames ago, the grey fraction that was just measured was the result of that control action.
  // TODO: Lower latency to 2 frames, by using the histogram outputted by the sensor we can do AE before the debayering is complete

  // Offset idx by one to not get stuck in self loop
  const float cur_ev_ = cur_ev[(frame_id - 1) % 3] * sensor->ev_scale;

  // Scale target grey between min and 0.4 depending on lighting conditions
  float new_target_grey = std::clamp(0.4 - 0.3 * log2(1.0 + sensor->target_grey_factor*cur_ev_) / log2(6000.0), target_grey_minimums[camera_num], 0.4);
  float target_grey = (1.0 - k_grey) * target_grey_fraction + k_grey * new_target_grey;

  float desired_ev = std::clamp(cur_ev_ / sensor->ev_scale * target_grey / grey_frac, sensor->min_ev, sensor->max_ev);
  float k = (1.0 - k_ev) / 3.0;
  desired_ev = (k * cur_ev[0]) + (k * cur_ev[1]) + (k * cur_ev[2]) + (k_ev * desired_ev);

  // Hysteresis around high conversion gain
  // We usually want this on since it results in lower noise, but turn off in very bright day scenes
  bool enable_dc_gain = dc_gain_enabled;
  if (!enable_dc_gain && target_grey < sensor->dc_gain_on_grey) {
    enable_dc_gain = true;
    dc_gain_weight = sensor->dc_gain_min_weight;
  } else if (enable_dc_gain && target_grey > sensor->dc_gain_off_grey) {
    enable_dc_gain = false;
    dc_gain_weight = sensor->dc_gain_max_weight;
  }

  if (enable_dc_gain && dc_gain_weight < sensor->dc_gain_max_weight) {dc_gain_weight += 1;}
  if (!enable_dc_gain && dc_gain_weight > sensor->dc_gain_min_weight) {dc_gain_weight -= 1;}

  // Simple brute force optimizer to choose sensor parameters to reach desired EV
  float best_score = 1e6;
  int best_gain = 0, best_time = 0;
  int min_g = std::max(gain_idx - 1, sensor->analog_gain_min_idx);
  int max_g = std::min(gain_idx + 1, sensor->analog_gain_max_idx);
  for (int g = min_g; g <= max_g; g++) {
    float gain = sensor->sensor_analog_gains[g] * get_gain_factor();

    // Compute optimal time for given gain
    int t = std::clamp(int(std::round(desired_ev / gain)), sensor->exposure_time_min, sensor->exposure_time_max);

    // Only go below recommended gain when absolutely necessary to not overexpose
    if (g < sensor->analog_gain_rec_idx && t > 20 && g < gain_idx) {
      continue;
    }

    float score = sensor->getExposureScore(desired_ev, t, g, gain, gain_idx);
    if (score < best_score) {
      best_score = score;
      best_gain = g;
      best_time = t;
    }
  }

  measured_grey_fraction = grey_frac;
  target_grey_fraction = target_grey;

  gain_idx = best_gain;
  exposure_time = best_time;
  dc_gain_enabled = enable_dc_gain;

  const float gain = sensor->sensor_analog_gains[gain_idx] * get_gain_factor();
  cur_ev[frame_id % 3] = exposure_time * gain;
}

inline Rect get_exposure_rect(int camera_num, float fl_pix, int width, int height) {
  // Metering targets in the 1208-row reference image, in wide, road, driver order.
  struct Target { int top, width, height; float focal_length; };
  constexpr Target targets[] = {
    {400, 1734, 524, 567.0f}, {160, 1734, 986, 2648.0f}, {242, 1736, 906, 567.0f},
  };
  const auto &target = targets[camera_num];
  const float scale = fl_pix / target.focal_length;
  const int half_width = int(scale * target.width / 2);
  const int above_center = int(scale * (1208 / 2 - target.top));
  return {std::max(0, width / 2 - half_width), std::max(0, height / 2 - above_center),
          std::min(int(scale * target.width), width / 2 + half_width),
          std::min(int(scale * target.height), height / 2 + above_center)};
}
