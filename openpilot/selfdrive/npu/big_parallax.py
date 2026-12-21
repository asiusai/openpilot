"""Hexagon v68 DSP BigDriving wrapper exporting the 3 Parallax internal taps:
  - early_raw:   int16[131072] (stages.3.downsample.0 output in HMX tile layout)
  - visual_raw:  int16[16384]  (head.fc output in HMX tile layout, st->features)
  - off_summary: float32[512]  (off_policy temporal transformer output, st->state_vec[0])
"""
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.big_ops import (
  BIG_STATE_C, BIG_DOWNSAMPLE_C,
  big_begin_frame, convnext_stem, convnext_banded_stage, convnext_downsample,
  convnext_stage, convnext_head_pool, temporal_transformer, big_head_linear,
)
from extra.hexagon.models.big_driving import BigDriving


def convnext_downsample_tap3(state: Tensor, params: Tensor, param_off: int) -> tuple[Tensor, Tensor]:
  """Stage-3 downsample that copies st->M.x (layer_norm_36, 2048 HVX vectors = 128x1024 int16) before HMX overwrites it."""
  early_raw = Tensor.empty(128 * 1024, dtype=dtypes.int16, device=state.device)
  fxn = dsp_kernel(
    f"convnext_ds_s3_tap_{param_off}",
    toplevel=BIG_DOWNSAMPLE_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$1;
    g_st = st; g_ctx = dsp_ctx;
    const uint8_t *cur = (const uint8_t *)$2 + {param_off};
    const int nc = 32, height = 8, width = 16, sites = 1, inputs = 128;
    const BigNormParams *p = (const BigNormParams *)big_take(&cur, 128 + 2 * nc * 128);
    DspJob j = {{0}}; j.p = p; j.tiles = nc; j.height = height; j.width = width; j.sites = sites; j.n = 2 * nc; j.hidden = inputs;
    int last = dsp_ctx->post(big_norm_x_task, &j, height * width / 32, 0, 0, 0, -1);
    DspJob cp = {{0}}; cp.z = (void *)$0; cp.p = st->M.x; cp.n = 2048;
    int copied = dsp_ctx->post(big_params_task, &cp, 1, 0, 0, 0, last);
    V *in = st->M.x + height * width * nc / 2, *out = st->M.x;
    j.band = 0; j.z = in;
    dsp_ctx->finish(dsp_ctx->post(big_patches_task, &j, sites, 0, 0, 0, last));
    dsp_ctx->finish(copied);
    const BigPlace q = {{ (uint8_t *)in, inputs * 2048, (uint8_t *)out, 2048, 2 * nc * 2048, 0, 0, 0, 0, 0 }};
    big_product(dsp_ctx, st, &q, inputs, 2 * nc, sites);
    j.b = out; j.x = st->M.x;
    last = dsp_ctx->post(big_flip_task, &j, sites, 0, 0, 0, -1);
    dsp_ctx->finish(last);
""",
  )
  res = Tensor.custom_kernel(early_raw, state, params, fxn=fxn)
  return res[1], res[0]


def big_extract_parallax_features(state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Expose (mean[512], off_state[512], on_state[512], visual_raw[16384 int16], state)."""
  mean = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  off = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  on = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  vis_raw = Tensor.empty(32 * 512, dtype=dtypes.int16, device=state.device)
  fxn = dsp_kernel(
    "big_extract_parallax_features",
    toplevel=BIG_STATE_C,
    body="""
    BigState *st = (BigState *)$4;
    for (int i = 0; i < 16; i++) {
      ((V *)$0)[i] = ((const V *)st->mean)[i];
      ((V *)$1)[i] = ((const V *)st->state_vec[0])[i];
      ((V *)$2)[i] = ((const V *)st->state_vec[1])[i];
    }
    for (int i = 0; i < 256; i++) ((V *)$3)[i] = st->features[i];
""",
  )
  res = Tensor.custom_kernel(mean, off, on, vis_raw, state, fxn=fxn)
  return res[0], res[1], res[2], res[3], res[4]


class BigDrivingParallax(BigDriving):
  """BigDriving subclass returning (outputs[2066], early_raw[131072 int16], visual_raw[16384 int16], off_summary[512])."""

  def _forward_parallax(self, pixels: Tensor, controls: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    p = self.poff
    params = self.params

    s = big_begin_frame(self.state, params, self.chunks, self.table_run, pixels, controls, self.run_count)
    s = convnext_stem(s, params, p["stem.1.0"])
    s = convnext_banded_stage(s, params, stage=0, param_off=p["stages.0.blocks.0.gelu"])
    s = convnext_downsample(s, params, stage=1, param_off=p["stages.1.downsample.0.0"])
    s = convnext_banded_stage(s, params, stage=1, param_off=p["stages.1.blocks.0.gelu"])
    s = convnext_downsample(s, params, stage=2, param_off=p["stages.2.downsample.0.0"])
    s = convnext_stage(s, params, stage=2, depth=27, param_off=p["stages.2.blocks.0.gelu"])
    s, early_raw = convnext_downsample_tap3(s, params, param_off=p["stages.3.downsample.0.0"])
    s = convnext_stage(s, params, stage=3, depth=3, param_off=p["stages.3.blocks.0.gelu"])
    s = convnext_head_pool(s, params, p["head.norm.0"])

    s = temporal_transformer(s, params, side=0, param_off=self.off_policy_off)
    s = temporal_transformer(s, params, side=1, param_off=self.on_policy_off)

    mean, off, on, visual_raw, s = big_extract_parallax_features(s)
    x, s = self._head_mlp(mean, s, 0)
    x, s = self._head_mlp(x, s, 1)
    lanes_etc, s = big_head_linear(x, s, 512, 928, bits=16)
    h, s = self._head_mlp(x, s, 2)
    pose, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(off, s, 3)
    plan, s = big_head_linear(h, s, 512, 992, bits=16)
    h, s = self._head_mlp(off, s, 4)
    lead, s = big_head_linear(h, s, 512, 160, bits=16)
    h, s = self._head_mlp(off, s, 5)
    lead_prob, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(off, s, 6)
    desire_st, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(on, s, 7)
    action, s = big_head_linear(h, s, 512, 32, bits=16)
    outputs = Tensor.cat(
      lanes_etc[:887],
      (pose * self.out_scales["pose"])[:12],
      lanes_etc[887:905],
      (plan * self.out_scales["plan"])[:990],
      (lead * self.out_scales["lead"])[:144],
      lead_prob[:3],
      desire_st[:8],
      (action * self.out_scales["action"])[:4],
    ).contiguous()
    return outputs, early_raw, visual_raw, off
