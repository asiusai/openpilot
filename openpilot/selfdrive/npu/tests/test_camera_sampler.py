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
      native_fn = hexagon_model._GATHER_NV12_6CH or _compile_sampler(Path(td))
      self.assertIsNotNone(native_fn)
      for transform in transforms:
        out_fallback = np.empty((6, h // 2, w // 2), dtype=np.uint8)
        with mock.patch.object(hexagon_model, "_GATHER_NV12_6CH", None):
          sampler.run(frame, transform, out_fallback)

        out_native = np.empty_like(out_fallback)
        with mock.patch.object(hexagon_model, "_GATHER_NV12_6CH", native_fn):
          sampler.run(frame, transform, out_native)

        np.testing.assert_array_equal(out_native, out_fallback)


if __name__ == "__main__":
  unittest.main()
