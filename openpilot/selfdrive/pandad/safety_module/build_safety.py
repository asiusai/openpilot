#!/usr/bin/env python3
"""Compile openpilot's opendbc/safety into a standalone Thumb-2 safety.bin for Panda H7.

Uses clang + ld.lld (available natively on Dragon VamOS) with arm-none-eabi-gcc
fallback on PCs without lld. Extracts PT_LOAD segments by LMA in pure Python so
no cross-objcopy binary is required.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def elf32_to_bin(elf_path: Path, out_path: Path, base_addr: int = 0x2000) -> None:
  elf = elf_path.read_bytes()
  if elf[:4] != b"\x7fELF" or elf[4] != 1 or elf[5] != 1:
    raise RuntimeError(f"not a 32-bit little-endian ELF: {elf_path}")
  e_phoff = struct.unpack_from("<I", elf, 28)[0]
  e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 42)

  segs: list[tuple[int, bytes]] = []
  max_end = base_addr
  for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, p_offset, _vaddr, p_paddr, p_filesz = struct.unpack_from("<IIIII", elf, off)
    if p_type == 1 and p_filesz > 0 and p_paddr >= base_addr:
      segs.append((p_paddr, elf[p_offset:p_offset + p_filesz]))
      max_end = max(max_end, p_paddr + p_filesz)

  if not segs:
    raise RuntimeError("no loadable PT_LOAD segments >= 0x2000")
  out = bytearray(max_end - base_addr)
  for p_paddr, data in segs:
    start = p_paddr - base_addr
    out[start:start + len(data)] = data

  magic, abi, img_size, ram_size = struct.unpack_from("<4I", out, 0)
  if magic != 0x46415341 or abi != 1 or img_size != len(out) or ram_size > 4096:
    raise RuntimeError(
      f"invalid safety.bin header: magic=0x{magic:08x} abi={abi} img_size={img_size} len={len(out)} ram={ram_size}"
    )
  out_path.write_bytes(out)


def _default_release_mode() -> bool:
  if os.environ.get("RELEASE") == "1":
    return True
  try:
    from openpilot.common.basedir import BASEDIR
    from openpilot.common.git import get_short_branch
    from openpilot.common.version import BUILD_METADATA_FILENAME, RELEASE_BRANCHES, build_metadata_from_dict

    meta_path = Path(BASEDIR) / BUILD_METADATA_FILENAME
    if meta_path.exists():
      return bool(build_metadata_from_dict(json.loads(meta_path.read_text())).release_channel)
    return get_short_branch(BASEDIR) in RELEASE_BRANCHES
  except Exception:
    return False


def main() -> int:
  args = sys.argv[1:]
  release_mode: bool | None = None
  if args and args[0] in ("--release", "--debug"):
    release_mode = args.pop(0) == "--release"

  if len(args) != 3:
    print("usage: build_safety.py [--release|--debug] <safety_module_dir> <opendbc_dir> <out_safety_bin>", file=sys.stderr)
    return 2

  if release_mode is None:
    release_mode = _default_release_mode()
  debug_defs = [] if release_mode else ["-DALLOW_DEBUG"]

  mod_dir = Path(args[0]).resolve()
  opendbc_dir = Path(args[1]).resolve()
  out_bin = Path(args[2]).resolve()
  entry_c = mod_dir / "safety_module_entry.c"
  linker_ld = mod_dir / "safety_module.ld"

  clang = shutil.which("clang")
  lld = shutil.which("ld.lld")
  arm_gcc = shutil.which("arm-none-eabi-gcc")

  with tempfile.TemporaryDirectory(prefix="safety-bin-") as tmp:
    tmp_dir = Path(tmp)
    obj = tmp_dir / "safety_module.o"
    elf = tmp_dir / "safety.elf"

    if clang and lld:
      subprocess.run([
        clang, "--target=thumbv7em-none-eabihf",
        "-mcpu=cortex-m7", "-mhard-float", "-mfpu=fpv5-d16",
        "-mlittle-endian", "-mthumb", "-nostdlib", "-ffreestanding", "-fno-builtin",
        "-std=gnu11", "-Wall", "-Wextra", "-Wstrict-prototypes", "-Werror",
        "-fdata-sections", "-ffunction-sections", "-Os", *debug_defs,
        f"-I{mod_dir}", f"-I{opendbc_dir}",
        "-c", str(entry_c), "-o", str(obj),
      ], check=True)
      subprocess.run([
        lld, "-T", str(linker_ld), "--gc-sections", "-e", "safety_module_header",
        str(obj), "-o", str(elf),
      ], check=True)
    elif arm_gcc:
      flags = [
        "-mcpu=cortex-m7", "-mhard-float", "-mfpu=fpv5-d16",
        "-mlittle-endian", "-mthumb", "-nostdlib", "-ffreestanding", "-fno-builtin",
        "-std=gnu11", "-Wall", "-Wextra", "-Wstrict-prototypes", "-Werror",
        "-fsingle-precision-constant", "-fdata-sections", "-ffunction-sections", "-Os",
        *debug_defs, f"-I{mod_dir}", f"-I{opendbc_dir}",
      ]
      subprocess.run([arm_gcc, *flags, "-c", str(entry_c), "-o", str(obj)], check=True)
      subprocess.run([
        arm_gcc, *flags, f"-T{linker_ld}", "-Wl,--gc-sections", str(obj), "-o", str(elf),
      ], check=True)
    else:
      print("ERROR: need clang+ld.lld or arm-none-eabi-gcc to build safety.bin", file=sys.stderr)
      return 1

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_bin.with_suffix(".bin.tmp")
    elf32_to_bin(elf, tmp_out)
    os.replace(tmp_out, out_bin)
  return 0


if __name__ == "__main__":
  sys.exit(main())
