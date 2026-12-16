# CBMC formal proofs for pandad CAN and SPI framing

Formal verification of `openpilot/selfdrive/pandad/can_framing.h` (used directly by `panda.cc` and `spi.cc`) with [CBMC](https://github.com/diffblue/cbmc) (6.11.0).

## Run

```bash
./openpilot/selfdrive/pandad/cbmc/run_cbmc.sh
```

## What is proved

Every proof runs with `--bounds-check`, `--pointer-check`, `--div-by-zero-check`, `--signed-overflow-check`, `--undefined-shift-check`, `--pointer-overflow-check`, and `--unwinding-assertions`:

1. `proof_can_len_to_dlc_bijection`: `can_len_to_dlc` is a bijection on valid CAN/CAN-FD lengths (`0..8, 12, 16, 20, 24, 32, 48, 64`) and rejects all invalid/oversized lengths with `0xFF`.
2. `proof_can_pack_bounds_and_bus`: `can_pack_packet` rejects `bus >= PANDA_BUS_OFFSET`, invalid lengths, and short output buffers, and writes a packet whose XOR checksum verifies to 0.
3. `proof_can_unpack_short_and_arbitrary_bounds`: `can_unpack_packet` has zero OOB reads on exact-size buffers of any length `0..80` (including `< 6` bytes where `size - sizeof(can_header)` previously underflowed) and keeps `src` within valid `uint8_t` bus/returned/rejected ranges.
4. `proof_pack_unpack_roundtrip_and_checksum`: lossless pack-to-unpack roundtrip across all 16 CAN/CAN-FD DLCs, plus detection of any single-byte corruption.
5. `proof_receive_buffer_leftover_invariant`: leftover bytes after unpacking are strictly `< sizeof(can_header) + 64` (70), proving `receive_buffer_size + RECV_SIZE <= sizeof(receive_buffer)` inductively.
6. `proof_can_maxout_junk_len_bounds`: `can_maxout_junk_len` never exceeds `RECV_SIZE`, even when `bulk_read` returns negative SPI error codes.
7. `proof_spi_framing_invariants`: IEEE-802.3 CRC-32 check vector (`0xCBF43926`), `spi_put_crc`/`spi_check_crc` roundtrip, `spi_resp_bounds_ok` bounds check against `SPI_BUF_SIZE`, and `spi_clamp_nack_sleep_us` overflow-free clamping in `[200, 2000]` us.
