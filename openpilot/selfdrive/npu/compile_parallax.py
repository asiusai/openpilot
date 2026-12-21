"""Compile BigDrivingParallax (Springbock big.safetensors) to a TinyJit .pkl artifact on the Hexagon DSP."""
import argparse
import base64
import pickle
import numpy as np
from tinygrad import Tensor, Device, TinyJit, Context
from tinygrad_repo.examples.openpilot.helpers import dump_pickle, load_pickle
from openpilot.selfdrive.npu.big_parallax import BigDrivingParallax

INPUT_SPECS = {
  "pixels": ((2 * 6 * 128 * 256,), "uint8"),
  "controls": ((12,), "float32"),
}
OUTPUT_SPECS = {
  "outputs": ((2066,), "float32"),
  "early_raw": ((128 * 1024,), "int16"),
  "visual_raw": ((32 * 512,), "int16"),
  "off_summary": ((512,), "float32"),
}


def _buffers(specs: dict, device: str) -> dict[str, Tensor]:
  return {k: Tensor(np.zeros(shape, dtype), device=device).realize() for k, (shape, dtype) in specs.items()}


def compile_parallax(weights: str, output: str) -> None:
  device = Device.DEFAULT
  model = BigDrivingParallax(weights, device)

  @TinyJit
  def run(output_buffers, **inputs):
    outs = model._forward_parallax(inputs["pixels"], inputs["controls"])
    for key, val in zip(("outputs", "early_raw", "visual_raw", "off_summary"), outs, strict=True):
      output_buffers[key].assign(val)
    Tensor.realize(*output_buffers.values())

  jits = {
    "run": run,
    "reset": TinyJit(lambda: model._reset_fn().realize()),
    "prepare_next": TinyJit(lambda: model._prepare_next_fn().realize()),
  }

  inputs = _buffers(INPUT_SPECS, device)
  outputs = _buffers(OUTPUT_SPECS, device)

  def frame(seed: int) -> None:
    r = np.random.default_rng(seed)
    inputs["pixels"].assign(Tensor(r.integers(0, 256, INPUT_SPECS["pixels"][0]).astype(np.uint8), device=device)).realize()
    inputs["controls"].assign(Tensor((r.standard_normal(12) * 0.1).astype(np.float32), device=device)).realize()

  def sequence(js: dict) -> list[dict[str, np.ndarray]]:
    js["reset"]()
    ys = []
    for i in range(3):
      frame(i)
      js["run"](output_buffers=outputs, **inputs)
      Device[device].synchronize()
      ys.append({k: outputs[k].numpy().copy() for k in OUTPUT_SPECS})
      js["prepare_next"]()
      Device[device].synchronize()
    return ys

  for _ in range(3):
    sequence(jits)
  expected = sequence(jits)
  assert any(not np.array_equal(expected[0]["outputs"], y["outputs"]) for y in expected[1:]), "outputs do not change with inputs"

  specs = {k: (shape, dtype, device) for k, (shape, dtype) in INPUT_SPECS.items()}
  out_specs = {k: (shape, dtype, device) for k, (shape, dtype) in OUTPUT_SPECS.items()}
  slices = {k: slice(*v) for k, v in model.meta["output_slices"].items()}
  metadata = {
    "metadata": {"output_slices": base64.b64encode(pickle.dumps(slices)).decode()},
    "input_shapes": {k: v[0] for k, v in INPUT_SPECS.items()},
    "output_shapes": {k: v[0] for k, v in OUTPUT_SPECS.items()},
  }
  dump_pickle({"metadata": metadata, **jits, "input_specs": specs, "output_specs": out_specs}, output)

  loaded = load_pickle(output, out_of_band=True)
  got = sequence({k: loaded[k] for k in jits})
  for e, g in zip(expected, got, strict=True):
    for k in OUTPUT_SPECS:
      np.testing.assert_array_equal(e[k], g[k])
  print(f"compiled big (parallax) -> {output}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("weights", help="Springbock big.safetensors")
  parser.add_argument("output", help="output big_tinygrad.pkl")
  args = parser.parse_args()
  with Context(DEV="DSP"):
    compile_parallax(args.weights, args.output)
