import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from openpilot.system.manager.build_cache import BuildCache


class TestBuildCache(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.cache = BuildCache(self.root)
    self.run_command('git', 'init', '-q')
    self.run_command('git', 'config', 'user.name', 'Build test')
    self.run_command('git', 'config', 'user.email', 'build@example.invalid')
    (self.root / '.gitignore').write_text('build/\n.sconsign.dblite\n*.o\nmain\n.venv/\n__pycache__/\n')
    (self.root / 'SConstruct').write_text("env = Environment()\nenv.Program('main', 'main.c')\n")
    (self.root / 'main.c').write_text('int main(void) { return 0; }\n')
    self.run_command('git', 'add', '.')
    self.run_command('git', 'commit', '-qm', 'Source')
    initial = self.cache.prepare()
    self.run_command(sys.executable, '-m', 'SCons', '-Q')
    self.cache.save(initial)
    assert self.cache.current()

  def run_command(self, *args):
    return subprocess.check_output(args, cwd=self.root, stderr=subprocess.STDOUT)

  def test_unchanged_build_and_runtime_bytecode(self):
    (self.root / '__pycache__').mkdir()
    (self.root / '__pycache__/module.pyc').write_bytes(b'bytecode')
    assert self.cache.current()

  def test_dirty_source_and_new_commit(self):
    (self.root / 'main.c').write_text('int main(void) { return 1; }\n')
    assert not self.cache.current()
    self.run_command('git', 'commit', '-qam', 'Changed source')
    assert not self.cache.current()

  def test_untracked_source(self):
    (self.root / 'new.h').write_text('#define VALUE 1\n')
    assert not self.cache.current()

  def test_missing_and_modified_output(self):
    output = self.root / 'main'
    original = output.read_bytes()
    stat = output.stat()
    output.write_bytes(b'corrupt' + original[7:])
    os.utime(output, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert not self.cache.current()
    output.unlink()
    assert not self.cache.current()

  def test_ignored_dependency_change(self):
    dependency = self.root / '.venv'
    dependency.mkdir()
    (dependency / 'library.py').write_text('VALUE = 1\n')
    assert not self.cache.current()
    self.cache.save(self.cache.source_state())
    assert self.cache.current()
    (dependency / 'library.py').write_text('VALUE = 2\n')
    assert not self.cache.current()

  def test_environment_change(self):
    with patch.dict(os.environ, {'CFLAGS': '-DNEW_FLAG'}):
      assert not self.cache.current()

  def test_system_virtualenv_change(self):
    with tempfile.TemporaryDirectory() as environment, patch.object(sys, 'prefix', environment):
      package = Path(environment) / 'build_dependency.py'
      package.write_text('VALUE = 1\n')
      initial = self.cache.prepare()
      self.run_command(sys.executable, '-m', 'SCons', '-Q')
      self.cache.save(initial)
      assert self.cache.current()
      package.write_text('VALUE = 2\n')
      assert not self.cache.current()

  def test_failed_build_does_not_keep_previous_record(self):
    self.cache.prepare()
    assert not self.cache.current()

  def test_source_edit_during_build_does_not_record_success(self):
    initial = self.cache.prepare()
    source = self.root / 'main.c'
    source.write_text(source.read_text())
    self.cache.save(initial)
    assert not self.cache.current()

  def test_invalid_record(self):
    for data in ('{', '[]', '{}'):
      with self.subTest(data=data):
        self.cache.path.write_text(data)
        assert not self.cache.current()

  def test_refreshed_package_symlink(self):
    package = self.root / '.venv'
    package.mkdir()
    link = self.root / 'package'
    link.symlink_to('.venv')
    self.run_command('git', 'add', 'package')
    self.run_command('git', 'commit', '-qm', 'Package link')
    self.cache.save(self.cache.source_state())
    assert self.cache.current()
    link.unlink()
    link.symlink_to('.venv')
    assert self.cache.current()

  def test_submodule_changes(self):
    with tempfile.TemporaryDirectory() as upstream:
      self.run_command('git', 'clone', '-q', str(self.root), upstream)
      self.run_command('git', '-c', 'protocol.file.allow=always', 'submodule', 'add', '-q', upstream, 'dependency')
      self.run_command('git', 'commit', '-qam', 'Add dependency')
      initial = self.cache.prepare()
      self.run_command(sys.executable, '-m', 'SCons', '-Q')
      self.cache.save(initial)
      assert self.cache.current()
      source = self.root / 'dependency/main.c'
      source.write_text('int main(void) { return 2; }\n')
      assert not self.cache.current()
      self.run_command('git', '-C', 'dependency', '-c', 'user.name=Build test', '-c', 'user.email=build@example.invalid',
                       'commit', '-qam', 'New dependency revision')
      assert not self.cache.current()
      self.run_command('git', '-C', 'dependency', 'reset', '--hard', 'HEAD~1')
      (self.root / 'dependency/new.h').write_text('#define NEW 1\n')
      assert not self.cache.current()

  def test_external_header_change(self):
    with tempfile.TemporaryDirectory() as include:
      header = Path(include) / 'value.h'
      header.write_text('#define VALUE 0\n')
      (self.root / 'main.c').write_text('#include "value.h"\nint main(void) { return VALUE; }\n')
      (self.root / 'SConstruct').write_text(f"env = Environment(CPPPATH=[{include!r}])\nenv.Program('main', 'main.c')\n")
      self.run_command('git', 'commit', '-qam', 'External header')
      initial = self.cache.prepare()
      self.run_command(sys.executable, '-m', 'SCons', '-Q')
      self.cache.save(initial)
      assert self.cache.current()
      header.write_text('#define VALUE 1\n')
      assert not self.cache.current()
      (self.root / 'main.c').write_text('int main(void) { return 0; }\n')
      (self.root / 'SConstruct').write_text("env = Environment()\nenv.Program('main', 'main.c')\n")
      self.run_command('git', 'commit', '-qam', 'Remove external dependency')
      header.unlink()
      Path(include).rmdir()
      initial = self.cache.prepare()
      self.run_command(sys.executable, '-m', 'SCons', '-Q')
      self.cache.save(initial)
      assert self.cache.current()

  def test_ignored_new_header(self):
    with (self.root / '.gitignore').open('a') as f:
      f.write('generated/\n')
    self.run_command('git', 'commit', '-qam', 'Ignore generated headers')
    initial = self.cache.prepare()
    self.run_command(sys.executable, '-m', 'SCons', '-Q')
    self.cache.save(initial)
    assert self.cache.current()
    (self.root / 'generated').mkdir()
    (self.root / 'generated/new.h').write_text('#define NEW 1\n')
    assert not self.cache.current()


if __name__ == '__main__':
  unittest.main()
