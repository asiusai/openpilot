#!/usr/bin/env python3
"""Asius: manual updates on VamOS. The updater checks or downloads only on request, and the launcher installs
only after an install request (install.py). A finalized update stays valid when the updater restarts."""
import datetime
import fcntl
import os
import queue
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import AGNOS, HARDWARE
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.common.time_helpers import system_time_valid
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
from openpilot.system.updated.updated import (
  FINALIZED, LOCK_FILE, OVERLAY_INIT, OVERLAY_MERGED, OVERLAY_METADATA, OVERLAY_UPPER, STAGING_ROOT,
  Updater, UserRequest, WaitTimeHelper, handle_agnos_update, run, set_consistent_flag, setup_git_options,
  write_time_to_param,
)
from openpilot.system.updated.vamos_update import prepare_vamos_update, vamos_update_supported

NO_INTERNET = "No internet connection. Connect the device to the internet and retry."
CHECK_TIMEOUT = 30
# VamOS mounts and removes the staging overlay via vamos-stack-overlay (VamOS docs/runtime.md).
# Every staging path belongs to vamos.
STACK_OVERLAY = ["sudo", "-n", "/usr/bin/vamos-stack-overlay"]


def network_unavailable(error: Exception) -> bool:
  if isinstance(error, subprocess.TimeoutExpired):
    return True
  output = str(getattr(error, 'output', '') or error)
  return re.search(r'could not resolve|temporary failure in name resolution|network is (?:unreachable|down)|' +
                   r'no route to host|failed to connect|connection (?:refused|reset)|' +
                   r'(?:connection|connect|read|request|operation) timed out', output, re.IGNORECASE) is not None


def dismount_overlay() -> None:
  if os.path.ismount(OVERLAY_MERGED):
    cloudlog.info("unmounting existing overlay")
    run([*STACK_OVERLAY, "unmount"])


def init_overlay() -> None:
  # Re-create the overlay if BASEDIR/.git has changed since we created the overlay
  if OVERLAY_INIT.is_file() and os.path.ismount(OVERLAY_MERGED):
    git_dir_path = os.path.join(BASEDIR, ".git")
    new_files = run(["find", git_dir_path, "-newer", str(OVERLAY_INIT)])
    if not len(new_files.splitlines()):
      return
    cloudlog.info(".git directory changed, recreating overlay")

  cloudlog.info("preparing new safe staging area")

  params = Params()
  params.put_bool("UpdateAvailable", False, block=True)
  set_consistent_flag(False)
  dismount_overlay()
  if os.path.isdir(OVERLAY_METADATA):
    run([*STACK_OVERLAY, "clean"])
  if os.path.isdir(STAGING_ROOT):
    shutil.rmtree(STAGING_ROOT)

  for dirname in [STAGING_ROOT, OVERLAY_UPPER, OVERLAY_METADATA, OVERLAY_MERGED]:
    os.mkdir(dirname, 0o755)

  if os.lstat(BASEDIR).st_dev != os.lstat(OVERLAY_MERGED).st_dev:
    raise RuntimeError("base and overlay merge directories are on different filesystems; not valid for overlay FS!")

  consistent_file = Path(os.path.join(BASEDIR, ".overlay_consistent"))
  if consistent_file.is_file():
    consistent_file.unlink()
  OVERLAY_INIT.touch()

  os.sync()
  if os.path.dirname(BASEDIR) != "/data" or STAGING_ROOT != "/data/safe_staging":
    raise RuntimeError("VamOS stages updates only for /data/<program> in /data/safe_staging")
  run([*STACK_OVERLAY, "mount", os.path.basename(BASEDIR)])

  git_diff = run(["git", "diff", "--submodule=diff"], OVERLAY_MERGED)
  params.put("GitDiff", git_diff, block=True)
  cloudlog.info(f"git diff output:\n{git_diff}")


def finalize_update(vamos_update_pending: bool = False) -> None:
  """Take the current OverlayFS merged view and finalize a copy outside of OverlayFS."""
  cloudlog.info("creating finalized version of the overlay")
  set_consistent_flag(False)

  if os.path.exists(FINALIZED):
    shutil.rmtree(FINALIZED)
  shutil.copytree(OVERLAY_MERGED, FINALIZED, symlinks=True)

  run(["git", "reset", "--hard"], FINALIZED)
  run(["git", "submodule", "foreach", "--recursive", "git", "reset", "--hard"], FINALIZED)

  cloudlog.info("Starting git cleanup in finalized update")
  t = time.monotonic()
  try:
    run(["git", "gc"], FINALIZED)
    lfs = os.path.join(FINALIZED, "tools/lfs.sh")
    run([lfs, "prune"] if os.path.isfile(lfs) else ["git", "lfs", "prune"], FINALIZED)
    cloudlog.event("Done git cleanup", duration=time.monotonic() - t)
  except subprocess.CalledProcessError:
    cloudlog.exception(f"Failed git cleanup, took {time.monotonic() - t:.3f} s")

  # Asius: a new download never carries an old install request
  for marker in (".install_requested", ".vamos_update_pending"):
    Path(FINALIZED, marker).unlink(missing_ok=True)
  if vamos_update_pending:
    Path(FINALIZED, ".vamos_update_pending").touch()
  set_consistent_flag(True)
  cloudlog.info("done finalizing overlay")


class RequestQueue(WaitTimeHelper):
  """Serves the check and download requests in order."""
  def __init__(self):
    self.requests: queue.SimpleQueue[int] = queue.SimpleQueue()
    super().__init__()

  def update_now(self, signum: int, frame) -> None:
    super().update_now(signum, frame)
    self.requests.put(UserRequest.FETCH)

  def check_now(self, signum: int, frame) -> None:
    super().check_now(signum, frame)
    self.requests.put(UserRequest.CHECK)


class ManualUpdater(Updater):
  @property
  def update_ready(self) -> bool:
    consistent_file = Path(os.path.join(FINALIZED, ".overlay_consistent"))
    if consistent_file.is_file():
      hash_mismatch = self.get_commit_hash(BASEDIR) != self.get_commit_hash(FINALIZED)
      branch_mismatch = self.get_branch(BASEDIR) != self.target_branch
      on_target_branch = self.get_branch(FINALIZED) == self.target_branch
      return (hash_mismatch or branch_mismatch) and on_target_branch
    return False

  def set_params(self, update_success: bool, failed_count: int, exception: str | None) -> None:
    super().set_params(update_success, failed_count, exception)
    if failed_count > 0:
      for alert in ("Offroad_ConnectivityNeeded", "Offroad_ConnectivityNeededPrompt"):
        set_offroad_alert(alert, False)

  def check_online(self) -> bool:
    """Returns False when there is no internet connection. A bounded request first: the stock check has no timeout."""
    self._has_internet = False
    setup_git_options(OVERLAY_MERGED)
    try:
      subprocess.check_output(["git", "ls-remote", "origin", "HEAD"], cwd=OVERLAY_MERGED, stderr=subprocess.STDOUT,
                              encoding='utf8', timeout=CHECK_TIMEOUT)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
      if network_unavailable(e):
        return False
      raise
    self.check_for_update()
    return True

  def fetch_update(self) -> None:
    cloudlog.info("attempting git fetch inside staging overlay")

    self.params.put("UpdaterState", "downloading...", block=True)
    self.params.remove("UpdaterProgress")

    set_consistent_flag(False)
    self.params.put_bool("UpdateAvailable", False, block=True)

    setup_git_options(OVERLAY_MERGED)

    run(["git", "config", "--replace-all", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], OVERLAY_MERGED)

    branch = self.target_branch
    # Historical commits can reference retired fork submodules. Fetch only the
    # parent here; the selected checkout's exact submodules are updated below.
    git_fetch_output = run(["git", "fetch", "--no-recurse-submodules", "origin", branch], OVERLAY_MERGED)
    cloudlog.info("git fetch success: %s", git_fetch_output)

    cloudlog.info("git reset in progress")
    # Check out without running the installed LFS client, the new checkout installs its own below
    nolfs = ["-c", "filter.lfs.process=", "-c", "filter.lfs.required=false", "-c", "core.hooksPath=/dev/null"]
    cmds = [
      ["git", *nolfs, "checkout", "--force", "--no-recurse-submodules", "-B", branch, "FETCH_HEAD"],
      ["git", "branch", "--set-upstream-to", f"origin/{branch}"],
      ["git", *nolfs, "reset", "--hard"],
      ["git", "clean", "-xdff"],
      ["git", "submodule", "sync", "--recursive"],
      ["git", "submodule", "update", "--init", "--recursive", "--depth=1"],
      ["git", "submodule", "foreach", "--recursive", "git", "reset", "--hard"],
    ]
    r = [run(cmd, OVERLAY_MERGED) for cmd in cmds]
    cloudlog.info("git reset success: %s", '\n'.join(r))

    # Only checkouts with LFS files need a client, so release updates don't depend on git-lfs
    if run(["git", "ls-files", ":(attr:filter=lfs)"], OVERLAY_MERGED):
      lfs = os.path.join(OVERLAY_MERGED, "tools/lfs.sh")
      run([lfs, "pull"] if os.path.isfile(lfs) else ["git", "lfs", "pull"], OVERLAY_MERGED)
    # Record the fetched HEAD so /data/launch.sh does not rewrite .git/ on the next boot before swap.
    Path(OVERLAY_MERGED, ".git/vamos-lfs-head").write_text(f"{self.get_commit_hash(OVERLAY_MERGED)}\n")

    vamos_update_pending = False
    if AGNOS:
      handle_agnos_update()
    elif vamos_update_supported():
      vamos_update_pending = prepare_vamos_update(OVERLAY_MERGED, HARDWARE.get_os_version(), set_consistent_flag)

    self.params.put("UpdaterState", "finalizing update...", block=True)
    if vamos_update_pending:
      self.params.put("UpdaterProgress", 99, block=True)
    finalize_update(vamos_update_pending)
    if vamos_update_pending:
      self.params.put("UpdaterProgress", 100, block=True)
    cloudlog.info("finalize success!")


def manual_update_loop(params: Params) -> None:
  updater = ManualUpdater()
  wait_helper = RequestQueue()
  update_failed_count = params.get("UpdateFailedCount") or 0

  # set initial state, keep the last failure visible after an updater restart
  params.put("UpdaterState", "idle", block=True)
  updater.set_params(False, update_failed_count, params.get("LastUpdateException"))

  while True:
    request = wait_helper.requests.get()

    exception = None
    try:
      if not system_time_valid():
        raise RuntimeError("Waiting for device time synchronization. Connect to the internet or the app and retry.")

      # check for update
      params.put("UpdaterState", "checking...", block=True)
      init_overlay()
      if not updater.check_online():
        exception = NO_INTERNET
      else:
        # download update
        if request == UserRequest.FETCH and updater.update_available:
          updater.fetch_update()
          write_time_to_param(params, "UpdaterLastFetchTime")
        update_failed_count = 0
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
      OVERLAY_INIT.unlink(missing_ok=True)
      if network_unavailable(e):
        updater._has_internet = False
        exception = NO_INTERNET
      else:
        update_failed_count += 1
        cloudlog.event("update process failed", cmd=e.cmd, output=e.output, returncode=getattr(e, "returncode", None))
        exception = f"command failed: {e.cmd}\n{e.output}"
    except Exception as e:
      update_failed_count += 1
      cloudlog.exception("manual update failed")
      exception = str(e)
      OVERLAY_INIT.unlink(missing_ok=True)

    try:
      params.put("UpdaterState", "idle", block=True)
      updater.set_params(exception is None, update_failed_count, exception)
    except Exception:
      cloudlog.exception("uncaught updated exception while setting params, shouldn't happen")


def main() -> None:
  # own process group, so manager also stops git gc's children
  os.setpgrp()
  params = Params()

  if params.get_bool("DisableUpdates"):
    cloudlog.warning("updates are disabled by the DisableUpdates param")
    sys.exit(0)

  with open(LOCK_FILE, 'w') as ov_lock_fd:
    try:
      fcntl.flock(ov_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
      raise RuntimeError("couldn't get overlay lock; is another instance running?") from e

    if Path(os.path.join(STAGING_ROOT, "old_openpilot")).is_dir():
      cloudlog.event("update installed")

    if not params.get("InstallDate"):
      t = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
      params.put("InstallDate", t, block=True)

    manual_update_loop(params)


if __name__ == "__main__":
  main()
