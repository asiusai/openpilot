import hashlib

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.dragon_backend import MODELS, SOURCES


class TestNpuModels(OpenpilotTestCase):
  def test_calibration_belongs_to_model(self):
    """A new ONNX file needs a new NPU conversion: see tinygrad_repo/examples/openpilot/hexagon/README.md."""
    for name, source in SOURCES.items():
      with self.subTest(source):
        data = (MODELS / source).read_bytes()
        # Without Git LFS the file is a pointer with the hash.
        sha256 = data.split(b'sha256:')[1][:64].decode() if data.startswith(b'version https://git-lfs') else hashlib.sha256(data).hexdigest()
        with np.load(MODELS / f'driving_npu/{name}-calibration.npz') as calibration:
          self.assertEqual(str(calibration['source']), sha256)
