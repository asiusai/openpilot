#!/usr/bin/env python3
"""dmonitoringmodeld on a Dragon: the stock loop of selfdrive/modeld with upstream dmonitoring_model.onnx fused with warp on the Adreno GPU."""
import argparse
import base64
import os
import pickle
import signal
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, dtypes
from tinygrad.dtype import _to_np_dtype

from msgq.visionipc import VisionBuf
from openpilot.common.realtime import config_realtime_process as _config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.model import DM_INPUT_SIZE
from openpilot.selfdrive.modeld import dmonitoringmodeld
from openpilot.selfdrive.npu.hexagon_model import finalize_devices, stop_on_signal
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

MODELS_DIR = Path(__file__).resolve().parent.parent / 'modeld' / 'models'
GPU_CTX = {'DEV': 'QCOM:IR3', 'IMAGE': 1, 'FLOAT16': 1, 'OPENPILOT_HACKS': 1}
BORDER_FILL = 16


def artifact_path(cam_w: int, cam_h: int) -> Path:
  return MODELS_DIR / f'dmonitoring_gpu_{cam_w}x{cam_h}_tinygrad.safetensors'


def _host_view(t: Tensor) -> np.ndarray:
  buf = cast(Any, t.uop.buffer)
  return np.frombuffer(buf.as_memoryview(allow_zero_copy=True), _to_np_dtype(t.dtype))


class GpuMonitoringState:
  """Upstream dmonitoring_model.onnx fused with NV12 luma warp in one QCOM:IR3 TinyJit with zero-copy DMA-BUF input."""

  def __init__(self, cam_w: int, cam_h: int):
    path = artifact_path(cam_w, cam_h)
    if not path.is_file() or path.stat().st_size <= 1024:
      raise FileNotFoundError(f'{path} missing; run scons to compile GPU driver monitoring model')

    with Context(**GPU_CTX):
      from tinygrad_repo.examples.openpilot.helpers import load_artifact
      jits = load_artifact(str(path))
      self.model_run = jits['run']
      self.output_slices = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))
      self.frame_size = get_nv12_info(cam_w, cam_h)[3]
      self.numpy_inputs = {'calib': np.zeros(jits['metadata']['input_shapes']['calib'], dtype=np.float32)}

      self._calib = Tensor(np.zeros((1, 3), dtype=np.float32), device='QCOM').realize()
      self._m_inv = Tensor(np.zeros((3, 3), dtype=np.float32), device='QCOM').realize()
      self.outputs = {
        name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize()
        for name, (shape, dtype, device) in jits['output_specs'].items()
      }

    self.device = Device['QCOM']
    self._calib_host = _host_view(self._calib)
    self._m_inv_host = _host_view(self._m_inv).reshape(3, 3)
    self._output_host = _host_view(self.outputs['outputs'])
    self._transform: np.ndarray | None = None
    self._blob_cache: dict[tuple[int, int], Tensor] = {}
    self._staging: Tensor | None = None
    self._staging_host: np.ndarray | None = None
    cloudlog.info(f'driver monitoring model on the GPU: {path.name} (QCOM:IR3, zero-copy DMA-BUF)')

  def _frame_tensor(self, buf: VisionBuf | np.ndarray) -> Tensor:
    if isinstance(buf, VisionBuf) and buf.fd >= 0:
      ptr = np.frombuffer(buf.data, dtype=np.uint8).ctypes.data
      key = (ptr, buf.fd)
      tensor = self._blob_cache.get(key)
      if tensor is None:
        if len(self._blob_cache) >= 32:
          self._blob_cache.clear()
        tensor = Tensor.from_blob(ptr, (self.frame_size,), fd=buf.fd, dtype='uint8', device='QCOM')
        self._blob_cache[key] = tensor
      return tensor

    if self._staging is None or self._staging_host is None:
      self._staging = Tensor(np.zeros((self.frame_size,), dtype=np.uint8), device='QCOM').realize()
      self._staging_host = _host_view(self._staging)
    data = buf.ravel() if isinstance(buf, np.ndarray) else np.frombuffer(buf.data, dtype=np.uint8)
    np.copyto(self._staging_host, data[:self.frame_size])
    return self._staging

  def run(self, buf: VisionBuf | np.ndarray, calib: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, float]:
    t1 = time.perf_counter()
    if self._transform is None or not np.array_equal(transform, self._transform):
      self._m_inv_host[:] = transform
      self._transform = transform.copy()
    self._calib_host[:] = calib

    frame_t = self._frame_tensor(buf)
    self.model_run(output_buffers=self.outputs, input_frame=frame_t, M_inv=self._m_inv, calib=self._calib)
    self.device.synchronize()
    output = self._output_host.copy()
    t2 = time.perf_counter()

    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')
    return output, t2 - t1


def compile_model(onnx_path: str, output_path: str, cam_w: int = 1344, cam_h: int = 760, benchmark_runs: int = 1) -> None:
  os.environ['JIT_BATCH_SIZE'] = '0'
  stride, _, _, frame_size = get_nv12_info(cam_w, cam_h)
  dm_w, dm_h = DM_INPUT_SIZE

  with Context(**GPU_CTX):
    from tinygrad.nn.onnx import OnnxRunner
    from tinygrad_repo.examples.openpilot.compile_onnx import onnx_metadata
    from tinygrad_repo.examples.openpilot.compile_warp import warp_perspective_tinygrad
    from tinygrad_repo.examples.openpilot.helpers import allocate_inputs, benchmark, load_artifact, save_artifact

    path = Path(onnx_path)
    runner = OnnxRunner(path)
    properties, output_shapes = onnx_metadata(path)
    metadata = {
      'metadata': properties,
      'input_shapes': {k: v.shape for k, v in runner.graph_inputs.items()},
      'output_shapes': output_shapes,
    }
    input_specs = {
      'input_frame': ((frame_size,), 'uint8', 'QCOM'),
      'M_inv': ((3, 3), 'float32', 'QCOM'),
      'calib': ((1, 3), 'float32', 'QCOM'),
    }
    out_key, out_shape = next(iter(output_shapes.items()))
    output_specs = {out_key: (tuple(out_shape), 'float32', 'QCOM')}

    def make_inputs(seed: int) -> dict[str, Any]:
      rng = np.random.default_rng(seed)

      def init(arrays: dict[str, np.ndarray]) -> None:
        arrays['input_frame'][...] = rng.integers(0, 256, (frame_size,), dtype=np.uint8)
        arrays['M_inv'][...] = np.array([[0.75, 0.0, 132.0], [0.0, 0.75, 113.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        arrays['calib'][...] = rng.standard_normal((1, 3)).astype(np.float32) * 0.05

      return allocate_inputs(input_specs, init) | {'output_buffers': allocate_inputs(output_specs)}

    @TinyJit(prune=True)
    def run(output_buffers, input_frame, M_inv, calib):
      warped = warp_perspective_tinygrad(
        input_frame[:cam_h * stride], M_inv, (dm_w, dm_h), (cam_h, cam_w), stride - cam_w, border_fill_val=BORDER_FILL
      ).reshape(1, dm_h * dm_w)
      outputs = runner({'input_img': warped, 'calib': calib})
      Tensor.realize(*(output_buffers[k].assign(v.cast(dtypes.float32)) for k, v in outputs.items()))

    inputs = make_inputs(42)
    expected = benchmark(run, **inputs)
    for _ in range(2):
      np.testing.assert_equal(benchmark(run, **inputs), expected)
    with np.testing.assert_raises(AssertionError):
      np.testing.assert_equal(benchmark(run, **make_inputs(43)), expected)

    for i in range(benchmark_runs):
      np.testing.assert_equal(benchmark(run, cb=lambda t, idx=i: print(f'  [{idx}/{benchmark_runs}] {t * 1e3:.2f} ms'), **inputs), expected)

    save_artifact(output_path, run, metadata=metadata, input_specs=input_specs, output_specs=output_specs)

    loaded = load_artifact(output_path)
    np.testing.assert_equal(benchmark(loaded['run'], **make_inputs(42)), expected)
    print(f'compiled GPU dmonitoring ({cam_w}x{cam_h}) -> {output_path}')


def config_realtime_process(cores: int | list[int], priority: int) -> None:
  del cores
  _config_realtime_process(5, priority)


def main():
  signal.signal(signal.SIGTERM, stop_on_signal)
  dmonitoringmodeld.ModelState = GpuMonitoringState  # ty: ignore[invalid-assignment]  # the stock loop makes its model with this name
  dmonitoringmodeld.config_realtime_process = config_realtime_process  # ty: ignore[invalid-assignment]  # keep CPU 7 free for modeld
  try:
    dmonitoringmodeld.main()
  finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    finalize_devices()


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--compile', nargs=2, metavar=('ONNX', 'OUTPUT'), help='compile fused GPU artifact from upstream dmonitoring_model.onnx')
  parser.add_argument('--cam-w', type=int, default=1344)
  parser.add_argument('--cam-h', type=int, default=760)
  parser.add_argument('--benchmark-runs', type=int, default=1)
  args = parser.parse_args()
  if args.compile:
    compile_model(args.compile[0], args.compile[1], args.cam_w, args.cam_h, args.benchmark_runs)
  else:
    try:
      main()
    except KeyboardInterrupt:
      cloudlog.warning('got SIGINT')
