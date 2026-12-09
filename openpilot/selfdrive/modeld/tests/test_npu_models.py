import hashlib

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.npu_models import MODELS, SOURCES, description


def source_sha256(source):
  # Without Git LFS the file is a pointer with the hash.
  with (MODELS / source).open('rb') as f:
    start = f.read(200)
    f.seek(0)
    return start.split(b'sha256:')[1][:64].decode() if start.startswith(b'version https://git-lfs') else hashlib.file_digest(f, 'sha256').hexdigest()


class TestNpuModels(OpenpilotTestCase):
  """A new model file needs a new NPU conversion: see the README files in tinygrad_repo/examples/openpilot/hexagon."""
  def test_npu_model_belongs_to_source(self):
    for name, source in SOURCES.items():
      with self.subTest(source):
        self.assertEqual(description(name)['source_sha256'], source_sha256(source))
