import subprocess
import time


def update_tinygrad(root, timeout=180.):
  """Move the submodule to its pinned commit, unless it contains that commit already. A plain git pull does not do it."""
  pinned = subprocess.run(['git', 'rev-parse', ':tinygrad_repo'], cwd=root, stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
  if subprocess.run(['git', '-C', 'tinygrad_repo', 'merge-base', '--is-ancestor', pinned, 'HEAD'], cwd=root, stderr=subprocess.DEVNULL).returncode == 0:
    return
  end = time.monotonic() + timeout
  while subprocess.run(['git', 'submodule', 'update', '--init', 'tinygrad_repo'], cwd=root).returncode:
    if time.monotonic() > end:
      raise RuntimeError('Cannot update tinygrad. Run git submodule update --init --recursive')
    time.sleep(5)
