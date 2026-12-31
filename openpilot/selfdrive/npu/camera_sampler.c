#include <stddef.h>
#include <stdint.h>

// Gather 4 Y planes and 2 interleaved NV12 UV planes (U at uv_idx[i], V at uv_idx[i] + 1).
// Caller guarantees all y_idx[i] < src_len and uv_idx[i] + 1 < src_len.
void gather_nv12_6ch(const uint8_t * __restrict src,
                     const uint32_t * __restrict y_idx,
                     const uint32_t * __restrict uv_idx,
                     uint8_t * __restrict dst,
                     size_t plane_len) {
  const size_t y_len = plane_len * 4;
  size_t i = 0;
  for (; i + 7 < y_len; i += 8) {
    dst[i + 0] = src[y_idx[i + 0]];
    dst[i + 1] = src[y_idx[i + 1]];
    dst[i + 2] = src[y_idx[i + 2]];
    dst[i + 3] = src[y_idx[i + 3]];
    dst[i + 4] = src[y_idx[i + 4]];
    dst[i + 5] = src[y_idx[i + 5]];
    dst[i + 6] = src[y_idx[i + 6]];
    dst[i + 7] = src[y_idx[i + 7]];
  }
  for (; i < y_len; ++i) {
    dst[i] = src[y_idx[i]];
  }

  uint8_t * __restrict u_dst = dst + y_len;
  uint8_t * __restrict v_dst = u_dst + plane_len;
  i = 0;
  for (; i + 3 < plane_len; i += 4) {
    const uint32_t o0 = uv_idx[i + 0];
    const uint32_t o1 = uv_idx[i + 1];
    const uint32_t o2 = uv_idx[i + 2];
    const uint32_t o3 = uv_idx[i + 3];
    u_dst[i + 0] = src[o0];
    v_dst[i + 0] = src[o0 + 1];
    u_dst[i + 1] = src[o1];
    v_dst[i + 1] = src[o1 + 1];
    u_dst[i + 2] = src[o2];
    v_dst[i + 2] = src[o2 + 1];
    u_dst[i + 3] = src[o3];
    v_dst[i + 3] = src[o3 + 1];
  }
  for (; i < plane_len; ++i) {
    const uint32_t o = uv_idx[i];
    u_dst[i] = src[o];
    v_dst[i] = src[o + 1];
  }
}
