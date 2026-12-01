"""Validate the last successful source build before starting SCons."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import tempfile

VERSION = 1
IGNORED_DIRS = {'.git', '__pycache__', '.cache'}
BUILD_ENV = ('PATH', 'PYTHONPATH', 'VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONUSERBASE', 'LD_LIBRARY_PATH',
             'LIBRARY_PATH', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'COMPILER_PATH',
             'CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CI', 'RELEASE', 'CERT', 'SCONSFLAGS', 'SCONS_LIB_DIR')
STATUS = ('status', '--porcelain=v2', '--branch', '-z', '--untracked-files=all', '--ignore-submodules=none')


class BuildCache:
  def __init__(self, root):
    self.root = Path(root).resolve()
    self.path = self.root / 'build/startup-state.json'

  def git(self, *args):
    return subprocess.check_output(['git', *args], cwd=self.root, stderr=subprocess.DEVNULL)

  def clean_commit(self):
    return self.status_commit(self.git(*STATUS))

  @staticmethod
  def status_commit(status):
    lines = status.split(b'\0')
    if any(line and not line.startswith(b'# ') for line in lines):
      return None
    return next((line[len(b'# branch.oid '):].decode() for line in lines if line.startswith(b'# branch.oid ')), None)

  def context(self):
    os_version = Path('/VERSION').read_text() if Path('/VERSION').is_file() else None
    return [VERSION, str(self.root), sys.executable, sys.prefix, list(sys.version_info), list(os.uname()), os_version,
            {name: os.environ.get(name) for name in BUILD_ENV}]

  @staticmethod
  def metadata(stat):
    return struct.pack('!QQQQQQ', stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

  def snapshot(self, external):
    digest = hashlib.sha256()
    visited = set()
    record_path = str(self.path)

    def walk(path):
      stat = os.stat(path)
      identity = (stat.st_dev, stat.st_ino)
      if identity in visited:
        return
      visited.add(identity)
      digest.update(os.fsencode(path) + b'\0')
      with os.scandir(path) as iterator:
        entries = sorted(iterator, key=lambda e: e.name)
      for entry in entries:
        if entry.path == record_path:
          continue
        if entry.is_dir(follow_symlinks=False):
          if entry.name not in IGNORED_DIRS:
            walk(entry.path)
          continue
        digest.update(os.fsencode(entry.name) + b'\0')
        if entry.is_symlink():
          # The launcher refreshes package symlinks each boot. Check destinations, not link creation times.
          digest.update(os.fsencode(os.readlink(entry.path)) + b'\0')
          if entry.is_dir():
            walk(os.path.realpath(entry.path))
          else:
            try:
              digest.update(self.metadata(entry.stat()))
            except FileNotFoundError:
              digest.update(b'missing\0')
        else:
          digest.update(self.metadata(entry.stat(follow_symlinks=False)))

    for path in [str(self.root), *external]:
      walk(path)
    return digest.hexdigest()

  def current(self):
    try:
      record = json.loads(self.path.read_text())
      if record['context'] != self.context() or not record['commit']:
        return False
      # Git checks source and submodules while we inspect dependency and output metadata.
      with subprocess.Popen(['git', *STATUS], cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as git:
        try:
          snapshot = self.snapshot(record['external'])
        finally:
          status, _ = git.communicate()
      return git.returncode == 0 and record['commit'] == self.status_commit(status) and record['snapshot'] == snapshot
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
      return False

  def source_state(self):
    commit = self.clean_commit()
    if commit is None:
      return None
    digest = hashlib.sha256()
    for name in self.git('ls-files', '--recurse-submodules', '-z').split(b'\0'):
      if name:
        path = self.root / os.fsdecode(name)
        digest.update(name + b'\0' + self.metadata(path.lstat()))
    return commit, digest.hexdigest()

  def prepare(self):
    try:
      self.path.unlink(missing_ok=True)
      return self.source_state()
    except (OSError, subprocess.CalledProcessError):
      return None

  def save(self, initial):
    if initial is None:
      return
    temporary = None
    try:
      if self.source_state() != initial:
        return
      # Use SCons' own signature database to include dependencies outside this checkout.
      # Loading it is needed only after a successful full check, never on the fast path.
      import SCons.dblite
      import sysconfig
      database = SCons.dblite.open(str(self.root / '.sconsign'), 'r')
      # Factory installs use the OS virtualenv instead of a checkout-local .venv.
      external = {sys.prefix} if sys.prefix != sys.base_prefix else {sysconfig.get_path('purelib'), sysconfig.get_path('platlib')}
      for directory in database.keys():
        path = Path(directory)
        if path.is_absolute() and not path.is_relative_to(self.root):
          # Deserializing also rejects an incomplete signature database.
          pickle.loads(database[directory])
          # SCons retains historical entries after a dependency is removed.
          if path.is_dir():
            external.add(str(path))
      database.close()
      external = sorted(external)
      self.path.parent.mkdir(parents=True, exist_ok=True)
      record = {'context': self.context(), 'commit': initial[0], 'external': external, 'snapshot': self.snapshot(external)}
      with tempfile.NamedTemporaryFile(mode='w', dir=self.path.parent, delete=False) as f:
        temporary = f.name
        json.dump(record, f, separators=(',', ':'))
        f.flush()
        os.fsync(f.fileno())
      os.replace(temporary, self.path)
    except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError, subprocess.CalledProcessError):
      pass  # Failure to record a build leaves normal SCons checking enabled.
    finally:
      if temporary is not None:
        Path(temporary).unlink(missing_ok=True)
