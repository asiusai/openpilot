import hashlib
import json

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.dragon_backend import BIG_SOURCE, MODELS, SOURCES


def source_sha256(source):
  # Without Git LFS the file is a pointer with the hash.
  with (MODELS / source).open('rb') as f:
    start = f.read(200)
    f.seek(0)
    return start.split(b'sha256:')[1][:64].decode() if start.startswith(b'version https://git-lfs') else hashlib.file_digest(f, 'sha256').hexdigest()


class TestNpuModels(OpenpilotTestCase):
  """A new model file needs a new NPU conversion: see the README files in tinygrad_repo/examples/openpilot/hexagon."""
  def test_calibration_belongs_to_model(self):
    for name, source in SOURCES.items():
      with self.subTest(source), np.load(MODELS / f'driving_npu/{name}-calibration.npz') as calibration:
        self.assertEqual(str(calibration['source']), source_sha256(source))

  def test_big_driving_model(self):
    self.assertEqual(json.loads((MODELS / 'driving_npu/big.json').read_bytes())['source_sha256'], source_sha256(BIG_SOURCE))
