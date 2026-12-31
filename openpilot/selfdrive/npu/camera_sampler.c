#include <stddef.h>
#include <stdint.h>

// Gather 4 Y planes (interleaved y_idx[4*i + 0..3]) and 2 NV12 UV planes (U at uv_idx[i], V at uv_idx[i] + 1).
// Single-pass 2x2 gather hits each source Y cache line once; non-temporal prefetch hides cold DRAM latency.
// Caller guarantees all y_idx[k] < src_len and uv_idx[i] + 1 < src_len.
void gather_nv12_6ch(const uint8_t * __restrict src,
                     const uint32_t * __restrict y_idx,
                     const uint32_t * __restrict uv_idx,
                     uint8_t * __restrict dst,
                     size_t plane_len) {
  enum { PREFETCH_DIST = 24 };
  uint8_t * __restrict p0 = dst;
  uint8_t * __restrict p1 = dst + plane_len;
  uint8_t * __restrict p2 = dst + plane_len * 2;
  uint8_t * __restrict p3 = dst + plane_len * 3;

  const size_t pf_end = plane_len > PREFETCH_DIST ? plane_len - PREFETCH_DIST : 0;
  size_t i = 0;
  for (; i < pf_end; ++i) {
    const uint32_t * __restrict pf = y_idx + (i + PREFETCH_DIST) * 4;
    __builtin_prefetch(src + pf[0], 0, 0);
    __builtin_prefetch(src + pf[1], 0, 0);
    const uint32_t * __restrict yi = y_idx + i * 4;
    p0[i] = src[yi[0]];
    p1[i] = src[yi[1]];
    p2[i] = src[yi[2]];
    p3[i] = src[yi[3]];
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
  for (; i < pf_end; ++i) {
    __builtin_prefetch(src + uv_idx[i + PREFETCH_DIST], 0, 0);
    const uint32_t o = uv_idx[i];
    u_dst[i] = src[o];
    v_dst[i] = src[o + 1];
  }
  for (; i < plane_len; ++i) {
    const uint32_t o = uv_idx[i];
    u_dst[i] = src[o];
    v_dst[i] = src[o + 1];
  }
}
