#ifndef BOARD_SAFETY_MODULE_ABI_H
#define BOARD_SAFETY_MODULE_ABI_H

#include <stdint.h>
#include <stdbool.h>

#include "opendbc/safety/can.h"

// Fixed STM32H7 memory map for the loadable opendbc/safety module.
// Core Panda enforces these regions with Cortex-M7 MPU (PRIVDEFENA = 0 during calls).
#define SAFETY_ITCM_BASE          0x00002000U  // 0x00000000..0x00001FFF is unmapped NULL guard
#define SAFETY_ITCM_MAX_SIZE      0x0000E000U  // 56 KB (0x00002000..0x0000FFFF)

#define SAFETY_STACK_BASE         0x20000000U  // 2 KB isolated stack (overflow below 0x20000000 faults)
#define SAFETY_STACK_SIZE         0x00000800U
#define SAFETY_STACK_TOP          (SAFETY_STACK_BASE + SAFETY_STACK_SIZE)

#define SAFETY_CALL_BUF_ADDR      0x20000800U  // 256 B shared call argument/status buffer
#define SAFETY_CALL_BUF_SIZE      0x00000100U

#define SAFETY_RAM_BASE           0x20001000U  // 4 KB isolated .data/.bss for safety.bin
#define SAFETY_RAM_SIZE           0x00001000U

// Dedicated 128 KB STM32H7 Flash A/B slots for loadable safety.bin (never touches Sector 0/1)
#define SAFETY_SLOT_A_SECTOR      2U
#define SAFETY_SLOT_A_ADDR        0x08040000U
#define SAFETY_SLOT_B_SECTOR      3U
#define SAFETY_SLOT_B_ADDR        0x08060000U
#define SAFETY_SLOT_SECTOR_SIZE   0x00020000U
#define SAFETY_SLOT_HEADER_SIZE   64U          // 2 x 256-bit STM32H7 flash words

#define SAFETY_MODULE_MAGIC       0x46415341U  // "ASAF"
#define SAFETY_MODULE_ABI_VERSION 1U
#define SAFETY_SLOT_MAGIC         0x544C5341U  // "ASLT"

// SafetyModuleStatus::flags bits
#define SAFETY_STATUS_CONTROLS_ALLOWED   (1U << 0)
#define SAFETY_STATUS_RELAY_MALFUNCTION  (1U << 1)
#define SAFETY_STATUS_RX_CHECKS_INVALID  (1U << 2)
#define SAFETY_STATUS_HEARTBEAT_ENGAGED  (1U << 3)
#define SAFETY_STATUS_REDUNDANCY_FAULT   (1U << 4)

// safety_module_info_t::flags bits (control request 0xe0)
#define SAFETY_INFO_LOADED               (1U << 0)
#define SAFETY_INFO_FAULTED              (1U << 1)
#define SAFETY_INFO_UPDATE_ERASING       (1U << 2)
#define SAFETY_INFO_UPDATE_READY         (1U << 3)
#define SAFETY_INFO_UPDATE_ERROR         (1U << 4)

// Control requests for the loadable safety module (0xe0..0xe3)
#define REQ_SAFETY_MODULE_INFO           0xe0U
#define REQ_SAFETY_UPDATE_BEGIN          0xe1U
#define REQ_SAFETY_UPDATE_COMMIT         0xe2U
#define REQ_SAFETY_FAULT_TEST            0xe3U
#define SPI_ENDPOINT_SAFETY_WRITE        4U

typedef struct {
  uint16_t current_safety_mode;
  uint16_t current_safety_param;
  uint16_t alternative_experience;
  uint8_t flags;
  uint8_t reserved;
} SafetyModuleStatus;

typedef struct {
  CANPacket_t pkt;
  SafetyModuleStatus status;
  uint32_t arg0;
  uint32_t arg1;
} SafetyCallBuf;

// Header placed at fixed address SAFETY_ITCM_BASE (0x00002000) in safety.bin.
// All function pointers are Thumb addresses in [SAFETY_ITCM_BASE, SAFETY_ITCM_BASE + image_size).
typedef struct {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t image_size;
  uint32_t ram_size;
  uint32_t fn_init_module;
  uint32_t fn_set_hooks;
  uint32_t fn_rx_hook;
  uint32_t fn_tx_hook;
  uint32_t fn_fwd_hook;
  uint32_t fn_tick;
  uint32_t fn_heartbeat;
  uint32_t fn_hb_check;
  uint32_t fn_alt_exp;
  uint32_t fn_fault_test;
  uint32_t reserved[2];
} SafetyModuleHeader;

// On-flash A/B slot header (64 bytes, written atomically after payload programming).
typedef struct {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t payload_len;
  uint32_t generation;
  uint32_t payload_crc32;
  uint32_t flags;
  uint8_t sha256[32];
  uint32_t reserved;
  uint32_t header_crc32;
} SafetySlotHeader;

// Host-visible summary returned by REQ_SAFETY_MODULE_INFO (0xe0).
typedef struct __attribute__((packed)) {
  uint8_t active_slot;
  uint8_t abi_version;
  uint8_t flags;
  uint8_t fault_count;
  uint32_t generation;
  uint32_t code_size;
  uint8_t sha256[32];
} safety_module_info_t;

#endif  // BOARD_SAFETY_MODULE_ABI_H
