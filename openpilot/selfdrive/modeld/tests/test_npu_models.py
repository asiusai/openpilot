from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.npu_models import FILES, MODELS, SOURCES, description, sha256


class TestNpuModels(OpenpilotTestCase):
  """A new model file needs a new NPU conversion: see the README files in tinygrad_repo/examples/openpilot/hexagon."""
  def test_npu_model_belongs_to_source(self):
    for name, source in SOURCES.items():
      with self.subTest(source):
        self.assertEqual(description(name)['source_sha256'], sha256(MODELS / source))
        self.assertEqual(description(name)['model_sha256'], sha256(FILES / f'{name}.bin'))
