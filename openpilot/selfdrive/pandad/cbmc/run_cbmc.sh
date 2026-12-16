#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPILOT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
CBMC="${CBMC:-$(command -v cbmc || echo "$HOME/.local/bin/cbmc")}"

if [[ ! -x "$CBMC" ]]; then
  echo "error: cbmc binary not found (set CBMC=/path/to/cbmc)" >&2
  exit 1
fi

PANDA_INCLUDE="${PANDA_INCLUDE:-${OPENPILOT_ROOT}}"
OPENDBC_INCLUDE="${OPENDBC_INCLUDE:-${OPENPILOT_ROOT}/opendbc_repo}"

echo "CBMC: $("$CBMC" --version)"

COMMON_FLAGS=(
  --bounds-check
  --pointer-check
  --div-by-zero-check
  --signed-overflow-check
  --undefined-shift-check
  --pointer-overflow-check
  --unwinding-assertions
  -I"${OPENPILOT_ROOT}/openpilot"
  -I"${PANDA_INCLUDE}"
  -I"${OPENDBC_INCLUDE}"
)

PASSED=0
FAILED=0
OUT_FILE="$(mktemp)"
trap 'rm -f "$OUT_FILE"' EXIT

run_proof() {
  local func="$1"
  shift
  local t0 t1 ms
  t0=$(date +%s%3N)
  if "$CBMC" "${COMMON_FLAGS[@]}" "$@" --function "$func" "${SCRIPT_DIR}/proof_pandad.c" >"$OUT_FILE" 2>&1; then
    t1=$(date +%s%3N)
    ms=$((t1 - t0))
    printf "%-48s PASS (%5d ms)\n" "$func" "$ms"
    PASSED=$((PASSED + 1))
  else
    t1=$(date +%s%3N)
    ms=$((t1 - t0))
    printf "%-48s FAIL (%5d ms)\n" "$func" "$ms"
    grep -E "FAILURE|VERIFICATION|ERROR|error" "$OUT_FILE" | head -n 20
    FAILED=$((FAILED + 1))
  fi
}

echo "== pandad CAN & SPI framing (openpilot/selfdrive/pandad/can_framing.h) =="
run_proof proof_can_len_to_dlc_bijection --unwind 10
run_proof proof_can_pack_bounds_and_bus --unwind 75
run_proof proof_can_unpack_short_and_arbitrary_bounds --unwind 85
run_proof proof_pack_unpack_roundtrip_and_checksum --unwind 75
run_proof proof_receive_buffer_leftover_invariant --unwind 145 --sat-solver cadical
run_proof proof_can_maxout_junk_len_bounds --unwind 5
run_proof proof_spi_framing_invariants --unwind 15

echo ""
echo "Summary: ${PASSED} passed, ${FAILED} failed"
exit "$FAILED"
