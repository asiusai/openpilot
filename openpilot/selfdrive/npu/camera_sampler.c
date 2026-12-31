#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Gather 4 Y planes (interleaved y_idx[4*i + 0..3]) and 2 NV12 UV planes (U at uv_idx[i], V at uv_idx[i] + 1).
// Stage writes in 64-byte stack blocks to avoid 32 KiB 4-way L1D cache set aliasing across planes on Cortex-A78,
// and issue non-temporal prefetches once per 8 pixels instead of every pixel.
// Caller guarantees all y_idx[k] < src_len and uv_idx[i] + 1 < src_len.
void gather_nv12_6ch(const uint8_t * __restrict src,
                     const uint32_t * __restrict y_idx,
                     const uint32_t * __restrict uv_idx,
                     uint8_t * __restrict dst,
                     size_t plane_len) {
  enum { PREFETCH_DIST = 24, BLOCK = 64 };
  uint8_t * __restrict p0 = dst;
  uint8_t * __restrict p1 = dst + plane_len;
  uint8_t * __restrict p2 = dst + plane_len * 2;
  uint8_t * __restrict p3 = dst + plane_len * 3;

  const size_t pf_blocks_end = plane_len > BLOCK + PREFETCH_DIST ? ((plane_len - PREFETCH_DIST) & ~(size_t)(BLOCK - 1)) : 0;
  const size_t blocks_end = plane_len & ~(size_t)(BLOCK - 1);

  size_t i = 0;
  for (; i < pf_blocks_end; i += BLOCK) {
    uint8_t b0[BLOCK], b1[BLOCK], b2[BLOCK], b3[BLOCK];
    for (size_t k = 0; k < BLOCK; ++k) {
      if ((k & 7) == 0) {
        const uint32_t * __restrict pf = y_idx + (i + k + PREFETCH_DIST) * 4;
        __builtin_prefetch(src + pf[0], 0, 0);
        __builtin_prefetch(src + pf[1], 0, 0);
      }
      const uint32_t * __restrict yi = y_idx + (i + k) * 4;
      b0[k] = src[yi[0]];
      b1[k] = src[yi[1]];
      b2[k] = src[yi[2]];
      b3[k] = src[yi[3]];
    }
    memcpy(p0 + i, b0, BLOCK);
    memcpy(p1 + i, b1, BLOCK);
    memcpy(p2 + i, b2, BLOCK);
    memcpy(p3 + i, b3, BLOCK);
  }
  for (; i < blocks_end; i += BLOCK) {
    uint8_t b0[BLOCK], b1[BLOCK], b2[BLOCK], b3[BLOCK];
    for (size_t k = 0; k < BLOCK; ++k) {
      const uint32_t * __restrict yi = y_idx + (i + k) * 4;
      b0[k] = src[yi[0]];
      b1[k] = src[yi[1]];
      b2[k] = src[yi[2]];
      b3[k] = src[yi[3]];
    }
    memcpy(p0 + i, b0, BLOCK);
    memcpy(p1 + i, b1, BLOCK);
    memcpy(p2 + i, b2, BLOCK);
    memcpy(p3 + i, b3, BLOCK);
  }
  for (; i < plane_len; ++i) {
    const uint32_t * __restrict yi = y_idx + i * 4;
    p0[i] = src[yi[0]];
    p1[i] = src[yi[1]];
    p2[i] = src[yi[2]];
    p3[i] = src[yi[3]];
  }

  uint8_t * __restrict u_dst = dst + plane_len * 4;
  uint8_t * __restrict v_dst = u_dst + plane_len;
  i = 0;
  for (; i < pf_blocks_end; i += BLOCK) {
    uint8_t bu[BLOCK], bv[BLOCK];
    for (size_t k = 0; k < BLOCK; ++k) {
      if ((k & 7) == 0) {
        __builtin_prefetch(src + uv_idx[i + k + PREFETCH_DIST], 0, 0);
      }
      const uint32_t o = uv_idx[i + k];
      bu[k] = src[o];
      bv[k] = src[o + 1];
    }
    memcpy(u_dst + i, bu, BLOCK);
    memcpy(v_dst + i, bv, BLOCK);
  }
  for (; i < blocks_end; i += BLOCK) {
    uint8_t bu[BLOCK], bv[BLOCK];
    for (size_t k = 0; k < BLOCK; ++k) {
      const uint32_t o = uv_idx[i + k];
      bu[k] = src[o];
      bv[k] = src[o + 1];
    }
    memcpy(u_dst + i, bu, BLOCK);
    memcpy(v_dst + i, bv, BLOCK);
  }
  for (; i < plane_len; ++i) {
    const uint32_t o = uv_idx[i];
    u_dst[i] = src[o];
    v_dst[i] = src[o + 1];
  }
}
