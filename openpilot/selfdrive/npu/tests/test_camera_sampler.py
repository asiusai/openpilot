import ctypes
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
from openpilot.selfdrive.npu import hexagon_model


def _compile_sampler(tmpdir: Path):
  cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
  if not cc:
    return None
  src = Path(hexagon_model.__file__).resolve().parent / "camera_sampler.c"
  out = tmpdir / "libcamera_sampler.so"
  subprocess.run([cc, "-O3", "-shared", "-fPIC", str(src), "-o", str(out)], check=True)
  lib = ctypes.CDLL(str(out))
  fn = lib.gather_nv12_6ch
  fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
  fn.restype = None
  return fn


class TestCameraSampler(unittest.TestCase):
  def test_native_and_fallback_match_numpy_reference(self):
    sampler = hexagon_model.CameraSampler(1344, 760)
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=sampler.size, dtype=np.uint8)
    w, h = MEDMODEL_INPUT_SIZE
    transforms = [
      np.array([[1.2, 0.01, 50.0], [-0.01, 1.2, 30.0], [1e-4, 2e-4, 1.0]], dtype=np.float32),
      np.array([[3.5, -0.2, -100.0], [0.2, 3.5, 400.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    ]

    with tempfile.TemporaryDirectory() as td:
      native_fn = _compile_sampler(Path(td)) or hexagon_model._GATHER_NV12_6CH
      self.assertIsNotNone(native_fn)
      for transform in transforms:
        out_fallback = np.empty((6, h // 2, w // 2), dtype=np.uint8)
        with mock.patch.object(hexagon_model, "_GATHER_NV12_6CH", None):
          sampler.run(frame, transform, out_fallback)

        out_native = np.empty_like(out_fallback)
        with mock.patch.object(hexagon_model, "_GATHER_NV12_6CH", native_fn):
          sampler.run(frame, transform, out_native)

        np.testing.assert_array_equal(out_native, out_fallback)

      # Also verify tail-only path when plane_len <= PREFETCH_DIST (24).
      small_len = 13
      small_y = rng.integers(0, sampler.size, size=(small_len, 4), dtype=np.uint32)
      small_uv = rng.integers(0, sampler.size - 1, size=(small_len,), dtype=np.uint32)
      small_out = np.empty((6, small_len), dtype=np.uint8)
      native_fn(frame.ctypes.data, small_y.ctypes.data, small_uv.ctypes.data, small_out.ctypes.data, small_len)
      expected = np.vstack([frame[small_y.T], frame[small_uv][None, :], frame[small_uv + 1][None, :]])
      np.testing.assert_array_equal(small_out, expected)


if __name__ == "__main__":
  unittest.main()
