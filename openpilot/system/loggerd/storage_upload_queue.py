"""Upload requests and progress for finished device recordings."""
import errno
import json
import os
import re
import subprocess
import time
from pathlib import Path

from openpilot.common.hardware.hw import Paths
from openpilot.common.utils import atomic_write

UPLOAD_ATTR_NAME = "user.upload"  # the marker of the upstream uploader
REQUEST_ATTR_NAME = "user.asius_upload_requested"
ERROR_ATTR_NAME = "user.asius_upload_error"
ATTR_VALUE = b"1"
AUTO_UPLOAD_FILES = {"qlog", "qlog.zst", "qcamera.mp4"}
ROUTE_FILES = AUTO_UPLOAD_FILES | {"rlog", "rlog.zst", "fcamera.mp4", "ecamera.mp4", "dcamera.mp4"}
MAX_FILE_BYTES = 128 * 1024 * 1024
ROUTE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+--[0-9]+$")


def _private_shm_dir() -> Path:
  path = Path(Paths.shm_path()) / f"asius-{os.getuid()}"
  path.mkdir(mode=0o700, parents=True, exist_ok=True)
  try:
    os.chmod(path, 0o700)
  except OSError:
    pass
  return path


STATUS_PATH = Path(Paths.shm_path()) / f"asius-{os.getuid()}" / "upload-progress.json"
REQUEST_STAMP_PATH = Path(Paths.shm_path()) / f"asius-{os.getuid()}" / "upload-requests.stamp"


def touch_request_stamp() -> None:
  try:
    _private_shm_dir()
    with atomic_write(str(REQUEST_STAMP_PATH), mode="wb", overwrite=True) as stream:
      stream.write(str(time.monotonic_ns()).encode())
    os.chmod(REQUEST_STAMP_PATH, 0o600)
  except OSError:
    pass


def clear_stale_locks(root: str | Path) -> bool:
  # Snapshot first. A logger starting after the process check creates a new route
  # outside this list. Never remove locks while an existing logger is running.
  locks = [path for path in Path(root).glob("*/*.lock")
           if ROUTE_SEGMENT_RE.fullmatch(path.parent.name) and not path.parent.is_symlink()]
  if not locks:
    return True
  if subprocess.run(["pgrep", "-x", "loggerd"], stdout=subprocess.DEVNULL, check=False).returncode != 1:
    return False
  for path in locks:
    path.unlink(missing_ok=True)
  return True


def attribute_set(path: str | Path, name: str) -> bool:
  # Requests and completion are written by different processes. Do not cache.
  try:
    return os.getxattr(path, name, follow_symlinks=False) == ATTR_VALUE
  except OSError as error:
    if error.errno in (errno.ENODATA, getattr(errno, "ENOATTR", errno.ENODATA)):
      return False
    raise


def upload_failure(path: str | Path) -> dict:
  try:
    failure = json.loads(os.getxattr(path, ERROR_ATTR_NAME, follow_symlinks=False))
    stat = os.stat(path, follow_symlinks=False)
    return failure if failure.get("size") == stat.st_size and failure.get("mtimeNs") == stat.st_mtime_ns else {}
  except (OSError, ValueError, AttributeError):
    return {}


def clear_failure(path: str | Path) -> None:
  try:
    os.removexattr(path, ERROR_ATTR_NAME, follow_symlinks=False)
  except OSError as error:
    if error.errno not in (errno.ENODATA, getattr(errno, "ENOATTR", errno.ENODATA)):
      raise


def record_failure(path: str | Path, invalid_recording: bool) -> None:
  stat = os.stat(path, follow_symlinks=False)
  reason = "Recording is incomplete or invalid" if invalid_recording else "Upload failed; retry scheduled"
  failure = {"size": stat.st_size, "mtimeNs": stat.st_mtime_ns, "permanent": invalid_recording, "reason": reason}
  os.setxattr(path, ERROR_ATTR_NAME, json.dumps(failure).encode(), follow_symlinks=False)


def request_uploads(root: str | Path, paths: list[str]) -> dict[str, list[str]]:
  if not isinstance(paths, list) or not 0 < len(paths) <= 256:
    raise ValueError("request between 1 and 256 recording files")
  root = Path(root).resolve()
  validated: dict[str, Path] = {}
  for relative in paths:
    if not isinstance(relative, str):
      raise ValueError("invalid recording path")
    parts = relative.split("/")
    if len(parts) != 2 or not ROUTE_SEGMENT_RE.fullmatch(parts[0]) or parts[1] not in ROUTE_FILES:
      raise ValueError("invalid recording path")
    path = root.joinpath(*parts)
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
      raise ValueError("recording is unavailable")
    if any(path.parent.glob("*.lock")):
      raise ValueError("recording is still being written")
    if not 0 < path.stat().st_size <= MAX_FILE_BYTES:
      raise ValueError("recording size is not supported")
    validated[relative] = path
  result: dict[str, list[str]] = {"queued": [], "uploaded": []}
  for relative, path in validated.items():
    if attribute_set(path, UPLOAD_ATTR_NAME):
      result["uploaded"].append(relative)
    else:
      clear_failure(path)
      os.setxattr(path, REQUEST_ATTR_NAME, ATTR_VALUE, follow_symlinks=False)
      result["queued"].append(relative)
  if result["queued"]:
    touch_request_stamp()
  return result


def _write_progress(value: dict) -> None:
  try:
    if STATUS_PATH.parent.name == f"asius-{os.getuid()}":
      _private_shm_dir()
    else:
      STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(str(STATUS_PATH), overwrite=True) as stream:
      json.dump(value | {"updated": time.monotonic()}, stream)
    os.chmod(STATUS_PATH, 0o600)
  except OSError:
    pass  # Progress reporting must not interrupt an upload.


def publish_error(path: str, error: str) -> None:
  _write_progress({"path": path, "sent": 0, "total": 0, "error": error})


def read_progress():
  try:
    value = json.loads(STATUS_PATH.read_text())
    return value if 0 <= time.monotonic() - value["updated"] < 180 else None
  except (OSError, ValueError, KeyError):
    return None


class ProgressReader:
  def __init__(self, stream, path, total):
    self.stream, self.path, self.total = stream, path, total
    self.last = -1.0
    self.publish(0, force=True)

  def __getattr__(self, name):
    return getattr(self.stream, name)

  def __len__(self):
    return self.total

  def publish(self, sent, force=False):
    now = time.monotonic()
    if not force and now - self.last < 0.25:
      return
    self.last = now
    _write_progress({"path": self.path, "sent": sent, "total": self.total})

  def read(self, size=-1):
    data = self.stream.read(size)
    # Reserve completion until the storage has confirmed the uploaded object.
    self.publish(min(self.stream.tell(), max(0, self.total - 1)))
    return data

  def complete(self):
    self.publish(self.total, force=True)
