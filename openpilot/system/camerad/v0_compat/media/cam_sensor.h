#pragma once

#include <cstdint>

struct i2c_random_wr_payload {
  uint32_t reg_addr;
  uint32_t reg_data;
};
