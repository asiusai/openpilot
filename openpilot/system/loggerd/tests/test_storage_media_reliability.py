import io
import tempfile
from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest import mock

from openpilot.system.loggerd import storage_media


class TestStorageMediaReliability(unittest.TestCase):
  def test_truncated_track_metadata_is_invalid_recording(self):
    truncated_track = storage_media.make_box(b"trak", storage_media.make_box(b"tkhd", b"\0"))
    malformed_mp4 = storage_media.make_box(b"moov", truncated_track) + storage_media.make_box(b"moof", b"")
    with tempfile.TemporaryDirectory() as tmp:
      source = Path(tmp) / "truncated.mp4"
      source.write_bytes(malformed_mp4)
      with self.assertRaises(storage_media.InvalidRecordingError):
        with storage_media.open_packaged_mp4(source, None, "owner", "path", None, None):
          self.fail("truncated MP4 must not be packaged")

    with self.assertRaises(storage_media.InvalidRecordingError):
      storage_media.parse_track(truncated_track, storage_media.read_boxes(truncated_track, 0, len(truncated_track))[0])

  def test_package_indexed_mp4_replaces_destination_atomically(self):
    with tempfile.TemporaryDirectory() as tmp:
      destination = Path(tmp) / "recording.mp4"
      destination.write_bytes(b"old")
      replace = storage_media.os.replace
      observed = {}

      def checked_replace(source, target):
        source = Path(source)
        target = Path(target)
        observed["same_directory"] = source.parent == target.parent
        observed["temp_contents"] = source.read_bytes()
        observed["old_contents"] = target.read_bytes()
        replace(source, target)

      with mock.patch.object(storage_media, "open_packaged_mp4", _packaged_reader(b"complete")), \
           mock.patch.object(storage_media.os, "replace", side_effect=checked_replace):
        result = storage_media.package_indexed_mp4("source.mp4", destination, None, "owner", "path", None, None)

      self.assertEqual(result, ({"indexed": True}, "checksum", "source-checksum", len(b"complete")))
      self.assertEqual(observed, {"same_directory": True, "temp_contents": b"complete", "old_contents": b"old"})
      self.assertEqual(destination.read_bytes(), b"complete")
      self.assertEqual(list(Path(tmp).iterdir()), [destination])

  def test_package_indexed_mp4_cleans_temp_file_when_replace_fails(self):
    with tempfile.TemporaryDirectory() as tmp:
      destination = Path(tmp) / "recording.mp4"
      destination.write_bytes(b"old")
      with mock.patch.object(storage_media, "open_packaged_mp4", _packaged_reader(b"partial")), \
           mock.patch.object(storage_media.os, "replace", side_effect=OSError("disk failure")):
        with self.assertRaisesRegex(OSError, "disk failure"):
          storage_media.package_indexed_mp4("source.mp4", destination, None, "owner", "path", None, None)

      self.assertEqual(destination.read_bytes(), b"old")
      self.assertEqual(list(Path(tmp).iterdir()), [destination])

  def test_package_indexed_mp4_cleans_temp_file_when_write_fails(self):
    class FailingReader:
      def __init__(self):
        self.reads = 0

      def read(self, _size):
        self.reads += 1
        if self.reads == 1:
          return b"partial"
        raise OSError("disk full")

    @contextmanager
    def packaged(*_args):
      yield FailingReader(), {"indexed": True}, "checksum", "source-checksum", 7

    with tempfile.TemporaryDirectory() as tmp:
      destination = Path(tmp) / "recording.mp4"
      destination.write_bytes(b"old")
      with mock.patch.object(storage_media, "open_packaged_mp4", packaged):
        with self.assertRaisesRegex(OSError, "disk full"):
          storage_media.package_indexed_mp4("source.mp4", destination, None, "owner", "path", None, None)

      self.assertEqual(destination.read_bytes(), b"old")
      self.assertEqual(list(Path(tmp).iterdir()), [destination])


def _packaged_reader(payload: bytes):
  @contextmanager
  def packaged(*_args):
    yield io.BytesIO(payload), {"indexed": True}, "checksum", "source-checksum", len(payload)
  return packaged
