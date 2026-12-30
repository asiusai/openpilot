#!/usr/bin/env python3
import sys
import os
import subprocess

# NOTE: Do NOT import anything here that needs be built (e.g. params)
from openpilot.common.basedir import BASEDIR
from openpilot.common.spinner import Spinner
from openpilot.common.text_window import TextWindow
from openpilot.common.hardware import HARDWARE, AGNOS

def build() -> None:
  if os.path.isfile("/ASIUS"):
    try:
      os.unlink(os.path.join(BASEDIR, ".build_stamp"))
    except FileNotFoundError:
      pass

  spinner = Spinner()
  spinner.update_progress(0, 100)

  is_asius = os.path.isfile("/ASIUS")
  if is_asius:
    # Uncap all 8 cores to hardware max clocks during offroad builds (fall back on older VamOS).
    res = subprocess.run(["sudo", "-n", "/usr/bin/vamos-hardware", "power-save", "full"], check=False)
    if res.returncode != 0:
      HARDWARE.set_power_save(False)
    try:
      os.sched_setaffinity(0, range(8))
    except OSError:
      pass
  else:
    HARDWARE.set_power_save(False)
    if AGNOS:
      os.sched_setaffinity(0, range(8))  # ensure we can use the isolcpus cores

  # building with all cores can result in using too much memory, so retry serially
  compile_output: list[bytes] = []
  jobs = (["-j8"], ["-j4"], ["-j1"]) if is_asius else ([], ["-j4"], ["-j1"])
  try:
    for parallelism in jobs:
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
  finally:
    if is_asius:
      HARDWARE.set_power_save(False)

  os.sync()

  if scons.returncode != 0:
    # Build failed log errors
    error_s = b"\n".join(compile_output).decode('utf8', 'replace')

    # Show TextWindow
    spinner.close()
    if not os.getenv("CI"):
      with TextWindow("openpilot failed to build\n \n" + error_s) as t:
        t.wait_for_exit()
    sys.exit(1)

if __name__ == "__main__":
  build()
