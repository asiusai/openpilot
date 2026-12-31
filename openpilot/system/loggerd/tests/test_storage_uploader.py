import tempfile
from pathlib import Path
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.system.loggerd.route_summary import summary_path
from openpilot.system.loggerd.storage_upload_queue import REQUEST_ATTR_NAME
from openpilot.system.loggerd.storage_uploader import StorageUploader
from openpilot.system.loggerd.uploader import UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE
from openpilot.system.loggerd.xattr_cache import setxattr


class _FakeKeys:
  identity = "52yB3TkPVYr5Mgj4WRV8kCdpN1wdnRWvYFVBdaNZBVtb"


class TestStorageUploaderQueue(OpenpilotTestCase):
  def _make_uploader(self, root: Path) -> StorageUploader:
    with mock.patch("openpilot.system.loggerd.storage_uploader.device_keys", return_value=_FakeKeys()):
      return StorageUploader(_FakeKeys.identity, str(root))

  def test_list_upload_files_skips_non_route_dirs_without_xattr(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir) / "realdata"
      (root / "boot").mkdir(parents=True)
      (root / "boot" / "bootlog.zst").write_bytes(b"boot")
      (root / ".summaries").mkdir(parents=True)
      (root / ".summaries" / "00000001--aaaaaaaaaa.json").write_text("{}")

      seg = root / "00000001--aaaaaaaaaa--0"
      seg.mkdir()
      qlog = seg / "qlog.zst"
      qcam = seg / "qcamera.mp4"
      rlog = seg / "rlog.zst"
      qlog.write_bytes(b"qlog")
      qcam.write_bytes(b"qcam")
      rlog.write_bytes(b"rlog")

      # Deleted route, locked segment, already-uploaded file, and symlinked file must all be skipped.
      del_seg = root / "00000002--bbbbbbbbbb--0"
      del_seg.mkdir()
      (del_seg / "qlog.zst").write_bytes(b"deleted")
      summary_path(root, "00000002--bbbbbbbbbb").with_suffix(".deleted").touch()

      lock_seg = root / "00000003--cccccccccc--0"
      lock_seg.mkdir()
      (lock_seg / "qlog.zst").write_bytes(b"locked")
      (lock_seg / "qlog.zst.lock").touch()

      uploader = self._make_uploader(root)
      xattr_calls: list[str] = []
      real_getxattr = __import__("openpilot.system.loggerd.storage_uploader", fromlist=["getxattr"]).getxattr

      def tracked_getxattr(path: str, name: str):
        xattr_calls.append(path)
        return real_getxattr(path, name)

      with mock.patch("openpilot.system.loggerd.storage_uploader.getxattr", side_effect=tracked_getxattr):
        items = list(uploader.list_upload_files(metered=True))

      assert [(name, key) for name, key, _ in items] == [
        ("qlog.zst", "00000001--aaaaaaaaaa--0/qlog.zst"),
        ("qcamera.mp4", "00000001--aaaaaaaaaa--0/qcamera.mp4"),
      ]
      assert all("/boot/" not in p and "/.summaries/" not in p for p in xattr_calls)

      # Requested non-auto file takes priority over automatic files once summary exists.
      setxattr(str(rlog), REQUEST_ATTR_NAME, b"1")
      next_item = uploader.next_file_to_upload(metered=True)
      assert next_item is not None and next_item[0] == "rlog.zst"

      # Marking uploaded excludes the file.
      setxattr(str(rlog), UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE)
      setxattr(str(qlog), UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE)
      setxattr(str(qcam), UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE)
      assert list(uploader.list_upload_files(metered=True)) == []
