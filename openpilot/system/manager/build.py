#!/usr/bin/env python3
import sys
import os
import subprocess

# NOTE: Do NOT import anything here that needs be built (e.g. params)
from openpilot.common.basedir import BASEDIR
from openpilot.system.manager.build_cache import BuildCache

def restore_boot_leds() -> None:
  """Give the LEDs back to the kernel startup comet: ledd took them in the last run, and starts again after the build."""
  from pathlib import Path
  for led in Path('/sys/class/leds').glob('asius:cam*'):
    try:
      for node in (led / 'device' / 'of_node').glob('led@*'):
        if (node / 'label').read_bytes().rstrip(b'\0').decode() == led.name:
          (led / 'trigger').write_text((node / 'linux,default-trigger').read_bytes().rstrip(b'\0').decode())
          break
    except OSError:
      pass


def build() -> None:
  if os.path.isfile('/ASIUS'):
    restore_boot_leds()
  cache = BuildCache(BASEDIR) if os.path.isfile('/ASIUS') else None
  if cache is not None and cache.current():
    print('Source, dependencies, and build outputs are unchanged.')
    return
  initial = cache.prepare() if cache is not None else None

  # Keep the unchanged-build check independent of hardware and UI imports.
  from openpilot.common.spinner import Spinner
  from openpilot.common.text_window import TextWindow
  from openpilot.common.hardware import HARDWARE, AGNOS, ASIUS_HARDWARE

  spinner = Spinner()
  spinner.update_progress(0, 100)

  HARDWARE.set_power_save(False)
  if AGNOS:
    os.sched_setaffinity(0, range(8))  # ensure we can use the isolcpus cores

  # building with all cores can result in using too much memory, so retry serially
  compile_output: list[bytes] = []
  for parallelism in ([], ["-j4"], ["-j1"]):
    compile_output.clear()
    with subprocess.Popen(["scons", *parallelism], cwd=BASEDIR, env={**os.environ, "PWD": BASEDIR}, stderr=subprocess.PIPE) as scons:
      assert scons.stderr is not None

      # Read progress from stderr and update spinner
      while scons.poll() is None:
        try:
          line = scons.stderr.readline()
          if line is None:
            continue
          line = line.rstrip()

          prefix = b'progress: '
          if line.startswith(prefix):
            progress = float(line[len(prefix):])
            spinner.update_progress(100 * min(1., progress / 100.), 100.)
          elif len(line):
            compile_output.append(line)
            print(line.decode('utf8', 'replace'))
        except Exception:
          pass

      # Drain and close the pipe before retrying or returning.
      for line in scons.stderr.read().split(b'\n'):
        line = line.rstrip()
        if len(line):
          compile_output.append(line)

    if scons.returncode == 0:
      break

  os.sync()

  if scons.returncode != 0:
    # Build failed log errors
    error_s = b"\n".join(compile_output).decode('utf8', 'replace')

    # ledd has not started yet. Leave a solid fault indication on screenless devices.
    if ASIUS_HARDWARE:
      from openpilot.selfdrive.v0.ledd import BOOT_BRIGHTNESS, RED, CameraLeds, uniform_channels
      CameraLeds().set_channels(uniform_channels(RED, BOOT_BRIGHTNESS), force=True)

    # Show TextWindow
    spinner.close()
    if not os.getenv("CI"):
      with TextWindow("openpilot failed to build\n \n" + error_s) as t:
        t.wait_for_exit()
    sys.exit(1)

  if cache is not None:
    cache.save(initial)

if __name__ == "__main__":
  build()
