from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.npu.model_files import MODELS, SMALL_SOURCES, SOURCES, description, sha256


class TestNpuModels(OpenpilotTestCase):
  """A new small model needs a new NPU conversion: see openpilot/selfdrive/npu/README.md. The big NPU model has its own source."""
  def test_small_models_belong_to_their_sources(self):
    for name, source in SMALL_SOURCES.items():
      with self.subTest(source):
        self.assertEqual(description(name)['source_sha256'], sha256(SOURCES / source))

  def test_model_files_belong_to_models_json(self):
    for name in ('driving', 'monitoring', 'big'):
      with self.subTest(name):
        self.assertEqual(description(name)['model_sha256'], sha256(MODELS / f'{name}.bin'))
