// Standalone opendbc/safety module entrypoint compiled to raw Thumb-2 binary (safety.bin).
// Executes in STM32H7 ITCMRAM (0x00002000) under Core Panda's Cortex-M7 MPU sandbox.
// Compiles freestanding with either arm-none-eabi-gcc or clang --target=thumbv7em-none-eabihf.

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

// Freestanding memory intrinsics so zero external libc/libgcc is required.
void *memcpy(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0U; i < n; i++) {
    d[i] = s[i];
  }
  return dst;
}

void *memset(void *dst, int val, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint8_t v = (uint8_t)val;
  for (size_t i = 0U; i < n; i++) {
    d[i] = v;
  }
  return dst;
}

void __aeabi_memcpy(void *dst, const void *src, size_t n) { (void)memcpy(dst, src, n); }
void __aeabi_memcpy4(void *dst, const void *src, size_t n) { (void)memcpy(dst, src, n); }
void __aeabi_memcpy8(void *dst, const void *src, size_t n) { (void)memcpy(dst, src, n); }
void __aeabi_memset(void *dst, size_t n, int val) { (void)memset(dst, val, n); }
void __aeabi_memset4(void *dst, size_t n, int val) { (void)memset(dst, val, n); }
void __aeabi_memset8(void *dst, size_t n, int val) { (void)memset(dst, val, n); }
void __aeabi_memclr(void *dst, size_t n) { (void)memset(dst, 0, n); }
void __aeabi_memclr4(void *dst, size_t n) { (void)memset(dst, 0, n); }
void __aeabi_memclr8(void *dst, size_t n) { (void)memset(dst, 0, n); }

static uint32_t g_safety_now_us = 0U;

uint32_t microsecond_timer_get(void) {
  return g_safety_now_us;
}

#include "safety_module_abi.h"
#include "opendbc/safety/safety.h"

// Linker symbols from safety_module.ld
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;
extern uint32_t _safety_image_size;
extern uint32_t _safety_ram_size;

static void fill_status(SafetyModuleStatus *out) {
  out->current_safety_mode = safety_setup.current_safety_mode;
  out->current_safety_param = safety_setup.current_safety_param;
  out->alternative_experience = (uint16_t)safety_setup.alternative_experience;
  uint8_t f = 0U;
  if (safety.controls_allowed) {
    f |= SAFETY_STATUS_CONTROLS_ALLOWED;
  }
  if (safety.relay_malfunction) {
    f |= SAFETY_STATUS_RELAY_MALFUNCTION;
  }
  if (safety.safety_rx_checks_invalid) {
    f |= SAFETY_STATUS_RX_CHECKS_INVALID;
  }
  if (safety.heartbeat_engaged) {
    f |= SAFETY_STATUS_HEARTBEAT_ENGAGED;
  }
  if (safety_redundancy_fault) {
    f |= SAFETY_STATUS_REDUNDANCY_FAULT;
  }
  out->flags = f;
  out->reserved = 0U;
}

static int32_t mod_init_module(uint32_t unused, SafetyCallBuf *buf) {
  (void)unused;
  const uint32_t *src = &_sidata;
  uint32_t *dst = &_sdata;
  while (dst < &_edata) {
    *dst++ = *src++;
  }
  dst = &_sbss;
  while (dst < &_ebss) {
    *dst++ = 0U;
  }
  fill_status(&buf->status);
  return 0;
}

static int32_t mod_set_hooks(uint32_t mode_param, SafetyCallBuf *buf) {
  uint16_t mode = (uint16_t)(mode_param & 0xFFFFU);
  uint16_t param = (uint16_t)(mode_param >> 16U);
  int rc = set_safety_hooks(mode, param);
  fill_status(&buf->status);
  return (int32_t)rc;
}

static int32_t mod_rx_hook(uint32_t now_us, SafetyCallBuf *buf) {
  g_safety_now_us = now_us;
  bool valid = safety_rx_hook(&buf->pkt);
  fill_status(&buf->status);
  return valid ? 1 : 0;
}

static int32_t mod_tx_hook(uint32_t now_us, SafetyCallBuf *buf) {
  g_safety_now_us = now_us;
  bool allowed = safety_tx_hook(&buf->pkt);
  fill_status(&buf->status);
  return allowed ? 1 : 0;
}

static int32_t mod_fwd_hook(uint32_t bus_addr, SafetyCallBuf *buf) {
  int bus = (int)(bus_addr >> 29U);
  int addr = (int)(bus_addr & 0x1FFFFFFFU);
  int dst = safety_fwd_hook(bus, addr);
  fill_status(&buf->status);
  return (int32_t)dst;
}

static int32_t mod_tick(uint32_t now_us, SafetyCallBuf *buf) {
  g_safety_now_us = now_us;
  safety_tick();
  fill_status(&buf->status);
  return 0;
}

static int32_t mod_heartbeat(uint32_t engaged, SafetyCallBuf *buf) {
  safety_heartbeat(engaged != 0U);
  fill_status(&buf->status);
  return 0;
}

static int32_t mod_hb_check(uint32_t unused, SafetyCallBuf *buf) {
  (void)unused;
  safety_heartbeat_check();
  fill_status(&buf->status);
  return 0;
}

static int32_t mod_alt_exp(uint32_t alt_exp, SafetyCallBuf *buf) {
  safety_alternative_experience((int)alt_exp);
  fill_status(&buf->status);
  return 0;
}

#ifdef ALLOW_DEBUG
static int32_t mod_fault_test(uint32_t kind, SafetyCallBuf *buf) {
  (void)buf;
  if (kind == 1U) {
    // NULL guard (ITCMRAM subregion 0 disabled: 0x00000000..0x00001FFF)
    volatile uint32_t *p = (volatile uint32_t *)0x00000000U;
    return (int32_t)(*p);
  } else if (kind == 2U) {
    // Peripheral MMIO write attempt (FDCAN1->IR at 0x4000A050)
    volatile uint32_t *p = (volatile uint32_t *)0x4000A050U;
    *p = 0xDEADBEEFU;
    __asm volatile ("dsb");
    return 0;
  } else if (kind == 3U) {
    // Core Panda DTCMRAM write attempt (0x20004000)
    volatile uint32_t *p = (volatile uint32_t *)0x20004000U;
    *p = 0xDEADBEEFU;
    __asm volatile ("dsb");
    return 0;
  } else if (kind == 4U) {
    // Stack overflow below SAFETY_STACK_BASE (0x20000000)
    __asm volatile ("ldr r0, =0x1FFFFFC0\n mov sp, r0\n push {r0-r3}\n");
    return 0;
  }
  return -1;
}
#endif

__attribute__((section(".safety_header"), used))
const SafetyModuleHeader safety_module_header = {
  .magic = SAFETY_MODULE_MAGIC,
  .abi_version = SAFETY_MODULE_ABI_VERSION,
  .image_size = (uint32_t)(uintptr_t)&_safety_image_size,
  .ram_size = (uint32_t)(uintptr_t)&_safety_ram_size,
  .fn_init_module = (uint32_t)(uintptr_t)mod_init_module,
  .fn_set_hooks = (uint32_t)(uintptr_t)mod_set_hooks,
  .fn_rx_hook = (uint32_t)(uintptr_t)mod_rx_hook,
  .fn_tx_hook = (uint32_t)(uintptr_t)mod_tx_hook,
  .fn_fwd_hook = (uint32_t)(uintptr_t)mod_fwd_hook,
  .fn_tick = (uint32_t)(uintptr_t)mod_tick,
  .fn_heartbeat = (uint32_t)(uintptr_t)mod_heartbeat,
  .fn_hb_check = (uint32_t)(uintptr_t)mod_hb_check,
  .fn_alt_exp = (uint32_t)(uintptr_t)mod_alt_exp,
#ifdef ALLOW_DEBUG
  .fn_fault_test = (uint32_t)(uintptr_t)mod_fault_test,
#else
  .fn_fault_test = 0U,
#endif
  .reserved = {0U, 0U},
};
