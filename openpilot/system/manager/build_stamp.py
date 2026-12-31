from __future__ import annotations

import os
import platform
import shutil
import stat
import sys
from collections.abc import Iterable
from pathlib import Path

STAMP_FILENAME = ".build_stamp"
TRACKED_ENV_VARS = ("RELEASE", "CERT", "CI", "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS")

_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1


def _fnv1a_64(text: str) -> int:
  h = _FNV_OFFSET
  for b in text.encode("utf-8", "surrogateescape"):
    h ^= b
    h = (h * _FNV_PRIME) & _MASK64
  return h


def _hash_dir(path: Path) -> tuple[int, int, int] | None:
  try:
    names = os.listdir(path)
  except OSError:
    return None
  count = 0
  total = 0
  xor = 0
  for name in names:
    if name == "__pycache__" or name.endswith(".pyc"):
      continue
    h = _fnv1a_64(name)
    count += 1
    total = (total + h) & _MASK64
    xor ^= h
  return count, total, xor


def _resolve_git_dir(repo_dir: Path) -> Path | None:
  dot_git = repo_dir / ".git"
  if dot_git.is_dir():
    return dot_git
  if dot_git.is_file():
    try:
      content = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
      return None
    if content.startswith("gitdir:"):
      rel = content[len("gitdir:"):].strip()
      return (repo_dir / rel).resolve()
  return None


def _git_head_files(repo_dir: Path) -> list[Path]:
  git_dir = _resolve_git_dir(repo_dir)
  if git_dir is None:
    return []
  paths: list[Path] = []
  head = git_dir / "HEAD"
  paths.append(head)
  paths.append(git_dir / "packed-refs")
  try:
    head_text = head.read_text(encoding="utf-8", errors="ignore").strip()
  except OSError:
    return paths
  if head_text.startswith("ref:"):
    ref = head_text[len("ref:"):].strip()
    if ref and not ref.startswith("/") and ".." not in ref.split("/"):
      paths.append(git_dir / ref)
  return paths


def _collect_glob_dirs(root: Path, extras: bool) -> list[Path]:
  roots = [
    root / "tinygrad_repo" / "tinygrad",
    root / "tinygrad_repo" / "extra" / "hexagon",
    root / "tinygrad_repo" / "examples" / "openpilot",
    root / "openpilot" / "selfdrive" / "npu" / "models",
    root / "openpilot" / "selfdrive" / "modeld" / "models",
  ]
  if extras:
    roots += [
      root / "opendbc_repo" / "opendbc" / "dbc" / "generator",
      root / "openpilot" / "tools" / "cabana" / "ui",
      root / "openpilot" / "tools" / "jotpluggler",
      root / "openpilot" / "cereal",
    ]
  dirs: list[Path] = []
  for base in roots:
    if not base.is_dir():
      continue
    for cur, subdirs, _ in os.walk(base):
      subdirs[:] = [d for d in subdirs if d != "__pycache__" and not d.startswith(".")]
      dirs.append(Path(cur))
  return dirs


def write_build_stamp(
  root: Path,
  file_paths: Iterable[str | Path],
  *,
  cc: str = "clang",
  cxx: str = "clang++",
  extras: bool = False,
  env_vars: dict[str, str] | None = None,
  stamp_path: Path | None = None,
) -> Path:
  root = root.resolve()
  env_map = os.environ if env_vars is None else env_vars
  out_path = stamp_path if stamp_path is not None else (root / STAMP_FILENAME)
  tmp_path = out_path.with_name(out_path.name + ".tmp")

  skip_prefixes = (
    "/tmp/scons_cache/",
    "/data/scons_cache/",
  )
  skip_exact = {
    str(out_path),
    str(tmp_path),
    str(root / ".sconsign.dblite"),
  }

  candidates: set[str] = set()
  for p in file_paths:
    s = os.path.abspath(os.fspath(p))
    if s in skip_exact or any(s.startswith(pref) for pref in skip_prefixes):
      continue
    if "/__pycache__/" in s or s.endswith(".pyc"):
      continue
    candidates.add(s)

  # Always track build scripts, manager check tool, OS/hardware markers, and toolchain binaries.
  static_paths: list[Path] = [
    root / "SConstruct",
    root / "launch_env.sh",
    root / ".gitmodules",
    root / "openpilot" / "system" / "manager" / "build.py",
    root / "openpilot" / "system" / "manager" / "build_stamp.py",
    root / "openpilot" / "system" / "manager" / "build_check",
    Path("/ASIUS"),
    Path("/AGNOS"),
    Path("/VERSION"),
    Path(sys.executable),
    Path("/usr/local/venv/pyvenv.cfg"),
  ]
  for tool in (cc, cxx, "arm-none-eabi-gcc", "cython"):
    if tool:
      resolved = shutil.which(tool)
      if resolved:
        static_paths.append(Path(resolved))

  # Track all SConscripts under the repository.
  for cur, subdirs, files in os.walk(root):
    subdirs[:] = [d for d in subdirs if d not in (".git", ".venv", "__pycache__", "build", ".cache", ".pytest_cache", ".ruff_cache")]
    if "SConscript" in files:
      static_paths.append(Path(cur) / "SConscript")

  # Track git HEAD/ref for root and panda (panda embeds git short SHA into firmware version).
  static_paths.extend(_git_head_files(root))
  static_paths.extend(_git_head_files(root / "panda"))

  for p in static_paths:
    s = os.path.abspath(os.fspath(p))
    if s not in skip_exact:
      candidates.add(s)

  file_records: list[tuple[int, int, str]] = []
  absent_paths: list[str] = []

  for path_str in sorted(candidates):
    if "\n" in path_str:
      continue
    try:
      st = os.stat(path_str)
    except FileNotFoundError:
      absent_paths.append(path_str)
      continue
    except OSError:
      continue
    if stat.S_ISDIR(st.st_mode):
      continue
    rec = f"FILE {st.st_mtime_ns // 1_000_000_000} {st.st_mtime_ns % 1_000_000_000} {st.st_size} {st.st_ino} {st.st_mode:x} {path_str}"
    file_records.append((st.st_dev, st.st_ino, rec))

  # Sort FILE checks by (device, inode) for sequential inode reads on cold boot.
  file_records.sort(key=lambda item: (item[0], item[1]))

  dir_records: list[str] = []
  for d in sorted(set(_collect_glob_dirs(root, extras))):
    ds = os.path.abspath(os.fspath(d))
    if "\n" in ds:
      continue
    h = _hash_dir(d)
    if h is not None:
      dir_records.append(f"DIR {h[0]} {h[1]:016x} {h[2]:016x} {ds}")

  lines: list[str] = ["V 1"]
  records: list[str] = []
  records.append(f"UNAME {platform.system()} {platform.machine()}")
  for key in TRACKED_ENV_VARS:
    val = env_map.get(key)
    if val is None:
      records.append(f"ENV {key} UNSET")
    elif "\n" not in val:
      records.append(f"ENV {key} SET {val}")
  records.extend(r[2] for r in file_records)
  records.extend(f"ABSENT {p}" for p in sorted(set(absent_paths)))
  records.extend(dir_records)

  lines.extend(records)
  lines.append(f"END {len(records)}")

  payload = ("\n".join(lines) + "\n").encode("utf-8")
  with open(tmp_path, "wb") as f:
    f.write(payload)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp_path, out_path)
  return out_path


class NoOpSpinner:
  """No-op build progress spinner for screenless Asius hardware."""
  def update_progress(self, cur: float, total: float) -> None:
    pass

  def update(self, spinner_text: str) -> None:
    pass

  def close(self) -> None:
    pass


def prepare_build(hardware, basedir: str | Path) -> None:
  import atexit
  import subprocess
  try:
    os.unlink(os.path.join(basedir, STAMP_FILENAME))
  except FileNotFoundError:
    pass
  # Uncap all 8 cores to hardware max clocks during offroad builds (fall back on older VamOS).
  if subprocess.run(["sudo", "-n", "/usr/bin/vamos-hardware", "power-save", "full"], check=False).returncode != 0:
    hardware.set_power_save(False)
  atexit.register(hardware.set_power_save, False)


def main() -> None:
  import subprocess

  from openpilot.common.basedir import BASEDIR
  from openpilot.common.hardware import HARDWARE

  prepare_build(HARDWARE, BASEDIR)
  os.sched_setaffinity(0, range(8))
  compile_output: list[bytes] = []
  returncode = 1
  for parallelism in (["-j8"], ["-j4"], ["-j1"]):
    compile_output.clear()
    with subprocess.Popen(["scons", *parallelism], cwd=BASEDIR, env={**os.environ, "PWD": BASEDIR},
                          stderr=subprocess.PIPE) as scons:
      assert scons.stderr is not None
      for line in iter(scons.stderr.readline, b""):
        line = line.rstrip()
        if line:
          compile_output.append(line)
          print(line.decode("utf-8", "replace"), file=sys.stderr, flush=True)
      returncode = scons.wait()
    if returncode == 0:
      break
  os.sync()
  if returncode:
    raise SystemExit(1)


def register_build_stamp(env, default_extras: bool = False) -> None:
  import atexit
  import SCons.Node.FS
  from SCons.Script import BUILD_TARGETS, GetBuildFailures, GetOption

  root_path = Path(env.Dir("#").abspath)
  if GetOption("clean"):
    try:
      (root_path / STAMP_FILENAME).unlink()
    except FileNotFoundError:
      pass
    return

  is_full_default = (
    not BUILD_TARGETS
    and not GetOption("no_exec")
    and not GetOption("help")
    and not GetOption("ccflags")
    and not GetOption("installers")
    and GetOption("extras") == default_extras
  )
  if not is_full_default:
    return

  def _write_stamp_on_success() -> None:
    if GetBuildFailures():
      return
    seen = set()
    stack = [env.Dir(".")]
    files = set()
    while stack:
      node = stack.pop().disambiguate()
      if node in seen:
        continue
      seen.add(node)
      if isinstance(node, SCons.Node.FS.File):
        files.add(node.abspath)
      # Include sources, explicit Depends, and scanner-discovered implicit headers.
      stack += (node.prerequisites or []) + node.all_children(scan=True)
    write_build_stamp(
      root_path,
      files,
      cc=str(env.get("CC", "clang")),
      cxx=str(env.get("CXX", "clang++")),
      extras=bool(GetOption("extras")),
    )

  atexit.register(_write_stamp_on_success)


if __name__ == "__main__":
  main()
