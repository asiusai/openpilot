import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from openpilot.system.asius.navigation import RouteStore


class FakeParams:
  def __init__(self, path: str):
    self.path = path
    self.values = {"NavDestination": {"name": "destination"}}

  def get_param_path(self) -> str:
    return self.path

  def get(self, key: str):
    return self.values.get(key)


class TestNavigationRouteLock(unittest.TestCase):
  def test_chunk_read_and_publish_cleanup_are_serialized(self):
    with tempfile.TemporaryDirectory() as tmp:
      params = FakeParams(str(Path(tmp) / "params"))
      store = RouteStore(params)
      destination = params.get("NavDestination")
      self.assertTrue(store.publish(destination, route={"coordinates": [[1, 2], [3, 4]]}))
      old_revision = store.state()["revision"]
      entered_read = threading.Event()
      allow_read = threading.Event()
      published = threading.Event()
      chunk_result: list[dict] = []
      real_read_bytes = Path.read_bytes

      def held_read(path: Path) -> bytes:
        if path.name == f"{old_revision}.gz":
          entered_read.set()
          if not allow_read.wait(2):
            raise TimeoutError("test did not release route read")
        return real_read_bytes(path)

      def read_chunk() -> None:
        chunk_result.append(store.chunk(old_revision))

      def publish_new_route() -> None:
        store.publish(destination, route={"coordinates": [[5, 6], [7, 8]]})
        published.set()

      with patch.object(Path, "read_bytes", held_read):
        reader = threading.Thread(target=read_chunk)
        reader.start()
        self.assertTrue(entered_read.wait(2))
        writer = threading.Thread(target=publish_new_route)
        writer.start()
        self.assertFalse(published.wait(0.05))
        allow_read.set()
        reader.join(2)
        writer.join(2)

      self.assertFalse(reader.is_alive())
      self.assertFalse(writer.is_alive())
      self.assertTrue(published.is_set())
      self.assertEqual(chunk_result[0]["revision"], old_revision)
      self.assertNotEqual(store.state()["revision"], old_revision)
      self.assertFalse((store.root / f"{old_revision}.gz").exists())


if __name__ == "__main__":
  unittest.main()
