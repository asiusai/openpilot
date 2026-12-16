#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "selfdrive/pandad/can_framing.h"

extern bool nondet_bool(void);
extern uint8_t nondet_uint8_t(void);
extern uint16_t nondet_uint16_t(void);
extern uint32_t nondet_uint32_t(void);
extern int nondet_int(void);

// 1. can_len_to_dlc is a bijection on valid CAN/CAN-FD lengths and rejects every invalid length
void proof_can_len_to_dlc_bijection(void) {
  size_t len = nondet_uint32_t();
  uint8_t dlc = can_len_to_dlc(len);

  bool valid_len = (len <= 8U) || (len == 12U) || (len == 16U) || (len == 20U) ||
                   (len == 24U) || (len == 32U) || (len == 48U) || (len == 64U);
  if (valid_len) {
    __CPROVER_assert(dlc < 16U, "valid length maps to valid 4-bit DLC");
    __CPROVER_assert(dlc_to_len[dlc] == len, "dlc_to_len inverts can_len_to_dlc");
  } else {
    __CPROVER_assert(dlc == 0xFFU, "invalid or oversized length rejected with 0xFF");
  }
}

// 2. can_pack_packet enforces bus < 4, valid length, buffer capacity, and zero-XOR checksum
void proof_can_pack_bounds_and_bus(void) {
  uint8_t buf[70];
  size_t cap = nondet_uint8_t();
  __CPROVER_assume(cap <= sizeof(buf));

  uint32_t addr = nondet_uint32_t();
  uint8_t bus = nondet_uint8_t();
  size_t len = nondet_uint8_t();
  uint8_t dat[64];
  for (size_t i = 0U; i < 64U; i++) {
    dat[i] = nondet_uint8_t();
  }

  size_t written = 0U;
  bool ok = can_pack_packet(buf, cap, addr, bus, dat, len, &written);

  if (bus >= PANDA_BUS_OFFSET) {
    __CPROVER_assert(!ok, "bus >= PANDA_BUS_OFFSET rejected");
  }
  if (can_len_to_dlc(len) == 0xFFU) {
    __CPROVER_assert(!ok, "invalid CAN/CAN-FD length rejected");
  }
  if (len <= 64U && (sizeof(struct can_header) + len) > cap) {
    __CPROVER_assert(!ok, "insufficient buffer capacity rejected");
  }
  if (ok) {
    __CPROVER_assert(written == sizeof(struct can_header) + len, "written size exact");
    __CPROVER_assert(written <= cap, "written within buffer capacity");
    __CPROVER_assert(can_calculate_checksum(buf, (uint32_t)written) == 0U, "packed checksum verifies to 0");
  }
}

// 3. can_unpack_packet has zero UB on arbitrary buffers of ANY size 0..80 (including size < 6!)
void proof_can_unpack_short_and_arbitrary_bounds(void) {
  uint8_t buf[80];
  uint32_t size = nondet_uint8_t();
  __CPROVER_assume(size <= sizeof(buf));
  for (uint32_t i = 0U; i < size; i++) {
    buf[i] = nondet_uint8_t();
  }

  // Test exact-size allocation (catches unsigned underflow on size < sizeof(can_header))
  uint8_t *exact = NULL;
  if (size > 0U) {
    exact = (uint8_t *)__CPROVER_allocate(size, 0);
    memcpy(exact, buf, size);
  } else {
    exact = buf;
  }

  size_t pos = 0U;
  struct can_header hdr;
  uint8_t dat[64];
  uint8_t dlen = 0U;
  uint8_t src = 0U;
  enum can_unpack_status st = can_unpack_packet(exact, size, &pos, &hdr, dat, &dlen, &src);

  if (size < sizeof(struct can_header)) {
    __CPROVER_assert(st == CAN_UNPACK_INCOMPLETE && pos == 0U, "short buffer (<6 bytes) returns INCOMPLETE without reading OOB");
  }
  if (st == CAN_UNPACK_OK) {
    __CPROVER_assert(pos == sizeof(struct can_header) + dlen, "pos advances by exact packet size");
    __CPROVER_assert(pos <= size, "pos never exceeds size");
    __CPROVER_assert(dlen <= 64U, "unpacked data_len <= 64");
    // src never overflows uint8_t even if both rejected and returned bits are set
    __CPROVER_assert(src < 8U || (src >= CAN_RETURNED_BUS_OFFSET && src < CAN_RETURNED_BUS_OFFSET + 8U) ||
                     (src >= CAN_REJECTED_BUS_OFFSET && src < CAN_REJECTED_BUS_OFFSET + 8U),
                     "unpacked src stays within valid bus/returned/rejected ranges");
  } else {
    __CPROVER_assert(pos == 0U, "incomplete or bad-checksum does not advance pos");
  }
}

// 4. Pack -> unpack lossless roundtrip + single-bit corruption detection
void proof_pack_unpack_roundtrip_and_checksum(void) {
  uint32_t addr = nondet_uint32_t() & 0x1FFFFFFFU;
  uint8_t bus = nondet_uint8_t() & 3U;
  uint8_t valid_lens[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64};
  size_t len = valid_lens[nondet_uint8_t() & 0x0FU];

  uint8_t dat[64];
  for (size_t i = 0U; i < 64U; i++) {
    dat[i] = nondet_uint8_t();
  }

  uint8_t wire[70];
  size_t written = 0U;
  __CPROVER_assert(can_pack_packet(wire, sizeof(wire), addr, bus, dat, len, &written), "pack succeeds");

  // Unpack succeeds and recovers exact (addr, extended, bus, len, payload)
  size_t pos = 0U;
  struct can_header hdr;
  uint8_t out_dat[64];
  uint8_t out_len = 0U;
  uint8_t out_src = 0U;
  enum can_unpack_status st = can_unpack_packet(wire, (uint32_t)written, &pos, &hdr, out_dat, &out_len, &out_src);
  __CPROVER_assert(st == CAN_UNPACK_OK, "unpack succeeds");
  __CPROVER_assert(pos == written, "unpack consumes exact packet");
  __CPROVER_assert(hdr.addr == addr, "addr roundtrips");
  __CPROVER_assert(hdr.extended == ((addr >= 0x800U) ? 1U : 0U), "extended flag exact");
  __CPROVER_assert(out_src == bus, "bus roundtrips");
  __CPROVER_assert(out_len == len, "len roundtrips");
  if (len > 0U) {
    size_t idx = nondet_uint8_t();
    __CPROVER_assume(idx < len);
    __CPROVER_assert(out_dat[idx] == dat[idx], "payload byte roundtrips");
  }

  // Flipping any non-zero bit in any byte of the wire packet is rejected unless DLC change truncates
  size_t flip_idx = nondet_uint8_t();
  __CPROVER_assume(flip_idx < written);
  uint8_t mask = nondet_uint8_t();
  __CPROVER_assume(mask != 0U);
  // Keep data_len_code intact so packet length stays equal to written
  if (flip_idx == 0U) {
    __CPROVER_assume((mask & 0xF0U) == 0U);
  }
  wire[flip_idx] ^= mask;
  size_t pos2 = 0U;
  enum can_unpack_status st2 = can_unpack_packet(wire, (uint32_t)written, &pos2, NULL, NULL, NULL, NULL);
  __CPROVER_assert(st2 == CAN_UNPACK_BAD_CHECKSUM, "any single-byte corruption fails checksum");
}

// 5. Inductive leftover invariant: from ANY offset pos <= size, whenever can_unpack_packet
//    stops with CAN_UNPACK_INCOMPLETE, leftover bytes (size - pos) < sizeof(can_header) + 64 (70),
//    proving receive_buffer_size + RECV_SIZE <= sizeof(receive_buffer) across arbitrary receives.
void proof_receive_buffer_leftover_invariant(void) {
  uint8_t buf[140];
  uint32_t size = nondet_uint8_t();
  __CPROVER_assume(size <= sizeof(buf));
  size_t pos = nondet_uint8_t();
  __CPROVER_assume(pos <= size);
  for (uint32_t i = 0U; i < sizeof(buf); i++) {
    buf[i] = nondet_uint8_t();
  }

  size_t pos_before = pos;
  enum can_unpack_status st = can_unpack_packet(buf, size, &pos, NULL, NULL, NULL, NULL);
  if (st == CAN_UNPACK_INCOMPLETE) {
    size_t leftover = size - pos;
    __CPROVER_assert(pos == pos_before, "INCOMPLETE does not move pos");
    __CPROVER_assert(leftover < sizeof(struct can_header) + 64U,
                     "leftover bytes strictly less than max packet size (70)");
  } else if (st == CAN_UNPACK_OK) {
    __CPROVER_assert(pos > pos_before && pos <= size, "OK strictly advances pos within size");
  }
}

// 6. can_maxout_junk_len never exceeds RECV_SIZE (even on negative SPI errors)
void proof_can_maxout_junk_len_bounds(void) {
  uint32_t recv_size = 0x4000U;
  int recv = nondet_int();
  uint32_t junk_len = can_maxout_junk_len(recv_size, recv);
  __CPROVER_assert(junk_len <= recv_size, "junk_len never overflows junk[RECV_SIZE]");
  if (recv <= 0) {
    __CPROVER_assert(junk_len == recv_size, "negative/zero recv caps junk_len at RECV_SIZE");
  } else if ((uint32_t)recv < recv_size) {
    __CPROVER_assert(junk_len == recv_size - (uint32_t)recv, "positive recv computes exact remainder");
  } else {
    __CPROVER_assert(junk_len == 0U, "full recv requests 0 junk bytes");
  }
}

// 7. SPI CRC-32 standard vector, put/check roundtrip, response bounds, and NACK sleep clamp
void proof_spi_framing_invariants(void) {
  // Standard IEEE 802.3 CRC-32 check vector: "123456789" -> 0xCBF43926
  const uint8_t vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  __CPROVER_assert(spi_crc32_compute(vec, 9U) == 0xCBF43926U, "CRC-32 matches zlib/IEEE-802.3 vector");

  // put_crc / check_crc roundtrip on symbolic 8-byte payload
  uint8_t frame[12];
  for (uint32_t i = 0U; i < 8U; i++) {
    frame[i] = nondet_uint8_t();
  }
  spi_put_crc(frame, 8U);
  __CPROVER_assert(spi_check_crc(frame, 8U), "put_crc/check_crc roundtrip passes");

  // Response bounds check prevents rx_buf OOB before spi_check_crc
  uint16_t resp_len = nondet_uint16_t();
  uint16_t max_rx_len = nondet_uint16_t();
  if (spi_resp_bounds_ok(resp_len, max_rx_len, 7U, 4U, 4096U)) {
    __CPROVER_assert(resp_len <= max_rx_len, "resp_len <= max_rx_len");
    __CPROVER_assert((uint32_t)7U + resp_len + 4U <= 4096U, "response fits inside SPI_BUF_SIZE");
  }

  // NACK sleep clamp never overflows signed int for ANY int nack_count
  int nack_count = nondet_int();
  unsigned int us = spi_clamp_nack_sleep_us(nack_count);
  __CPROVER_assert(us >= 200U && us <= 2000U, "NACK sleep always clamped in [200, 2000] us");
}
