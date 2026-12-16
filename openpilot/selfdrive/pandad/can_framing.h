#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "panda/board/can.h"

#define CAN_REJECTED_BUS_OFFSET 0xC0U
#define CAN_RETURNED_BUS_OFFSET 0x80U
#define PANDA_BUS_OFFSET 4

struct __attribute__((packed)) can_header {
  uint8_t reserved : 1;
  uint8_t bus : 3;
  uint8_t data_len_code : 4;
  uint8_t rejected : 1;
  uint8_t returned : 1;
  uint8_t extended : 1;
  uint32_t addr : 29;
  uint8_t checksum : 8;
};

enum can_unpack_status {
  CAN_UNPACK_BAD_CHECKSUM = -1,
  CAN_UNPACK_OK = 0,
  CAN_UNPACK_INCOMPLETE = 1,
};

static inline uint8_t can_len_to_dlc(size_t len) {
  if (len > 64U) {
    return 0xFFU;
  }
  uint8_t dlc;
  if (len <= 8U) {
    dlc = (uint8_t)len;
  } else if (len <= 24U) {
    dlc = (uint8_t)(8U + ((len - 8U) / 4U) + (((len % 4U) != 0U) ? 1U : 0U));
  } else {
    dlc = (uint8_t)(11U + (len / 16U) + (((len % 16U) != 0U) ? 1U : 0U));
  }
  if (dlc >= 16U || dlc_to_len[dlc] != len) {
    return 0xFFU;
  }
  return dlc;
}

static inline uint8_t can_calculate_checksum(const uint8_t *data, uint32_t len) {
  uint8_t checksum = 0U;
  for (uint32_t i = 0U; i < len; i++) {
    checksum ^= data[i];
  }
  return checksum;
}

static inline bool can_pack_packet(uint8_t *out_buf, size_t out_cap,
                                   uint32_t addr, uint8_t bus,
                                   const uint8_t *dat, size_t len,
                                   size_t *out_written) {
  if (bus >= PANDA_BUS_OFFSET) {
    return false;
  }
  uint8_t dlc = can_len_to_dlc(len);
  if (dlc == 0xFFU) {
    return false;
  }
  size_t msg_size = sizeof(struct can_header) + len;
  if (msg_size > out_cap) {
    return false;
  }

  struct can_header header;
  memset(&header, 0, sizeof(header));
  header.addr = addr & 0x1FFFFFFFU;
  header.extended = (addr >= 0x800U) ? 1U : 0U;
  header.data_len_code = dlc;
  header.bus = bus;
  header.checksum = 0U;

  memcpy(out_buf, &header, sizeof(header));
  if (len > 0U) {
    memcpy(out_buf + sizeof(header), dat, len);
  }
  header.checksum = can_calculate_checksum(out_buf, (uint32_t)msg_size);
  memcpy(out_buf, &header, sizeof(header));

  if (out_written != NULL) {
    *out_written = msg_size;
  }
  return true;
}

static inline enum can_unpack_status can_unpack_packet(const uint8_t *data, uint32_t size,
                                                       size_t *pos, struct can_header *out_hdr,
                                                       uint8_t *out_dat, uint8_t *out_len,
                                                       uint8_t *out_src) {
  if (*pos > size || (size - *pos) < sizeof(struct can_header)) {
    return CAN_UNPACK_INCOMPLETE;
  }

  struct can_header header;
  memcpy(&header, data + *pos, sizeof(header));

  const uint8_t data_len = dlc_to_len[header.data_len_code];
  const size_t msg_size = sizeof(struct can_header) + data_len;
  if ((size - *pos) < msg_size) {
    return CAN_UNPACK_INCOMPLETE;
  }

  if (can_calculate_checksum(data + *pos, (uint32_t)msg_size) != 0U) {
    return CAN_UNPACK_BAD_CHECKSUM;
  }

  uint8_t src = header.bus;
  if (header.rejected) {
    src = (uint8_t)(src + CAN_REJECTED_BUS_OFFSET);
  } else if (header.returned) {
    src = (uint8_t)(src + CAN_RETURNED_BUS_OFFSET);
  }

  if (out_hdr != NULL) {
    *out_hdr = header;
  }
  if (out_len != NULL) {
    *out_len = data_len;
  }
  if (out_src != NULL) {
    *out_src = src;
  }
  if (out_dat != NULL && data_len > 0U) {
    memcpy(out_dat, data + *pos + sizeof(header), data_len);
  }

  *pos += msg_size;
  return CAN_UNPACK_OK;
}

static inline uint32_t can_maxout_junk_len(uint32_t recv_size, int recv) {
  if (recv <= 0) {
    return recv_size;
  }
  if ((uint32_t)recv >= recv_size) {
    return 0U;
  }
  return recv_size - (uint32_t)recv;
}

static inline uint32_t spi_crc32_compute(const uint8_t *data, uint32_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  for (uint32_t i = 0U; i < len; i++) {
    crc ^= data[i];
    for (int j = 0; j < 8; j++) {
      crc = (crc & 1U) ? (0xEDB88320U ^ (crc >> 1U)) : (crc >> 1U);
    }
  }
  return crc ^ 0xFFFFFFFFU;
}

static inline void spi_put_crc(uint8_t *data, uint32_t len) {
  uint32_t crc = spi_crc32_compute(data, len);
  memcpy(data + len, &crc, sizeof(crc));
}

static inline bool spi_check_crc(const uint8_t *data, uint32_t len) {
  uint32_t crc = 0U;
  memcpy(&crc, data + len, sizeof(crc));
  return crc == spi_crc32_compute(data, len);
}

static inline bool spi_resp_bounds_ok(uint16_t resp_len, uint16_t max_rx_len,
                                      uint32_t resp_hdr_size, uint32_t crc_size,
                                      uint32_t buf_size) {
  if (resp_len > max_rx_len) {
    return false;
  }
  return ((uint64_t)resp_hdr_size + resp_len + crc_size) <= buf_size;
}

static inline unsigned int spi_clamp_nack_sleep_us(int nack_count) {
  if (nack_count <= 20) {
    return 200U;
  }
  if (nack_count >= 200) {
    return 2000U;
  }
  return (unsigned int)nack_count * 10U;
}
