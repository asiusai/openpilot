"""Asius: manual updates. The updater checks or downloads only on request, and the launcher installs
only after an install request (install.py). A finalized update stays valid when the updater restarts."""
import queue
import re
import subprocess

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.common.time_helpers import system_time_valid
from openpilot.system.updated.updated import OVERLAY_INIT, OVERLAY_MERGED, Updater, UserRequest, WaitTimeHelper, init_overlay, \
                                             setup_git_options, write_time_to_param

NO_INTERNET = "No internet connection. Connect the device to the internet and retry."
CHECK_TIMEOUT = 30


def network_unavailable(error: Exception) -> bool:
  if isinstance(error, subprocess.TimeoutExpired):
    return True
  output = str(getattr(error, 'output', '') or error)
  return re.search(r'could not resolve|temporary failure in name resolution|network is (?:unreachable|down)|' +
                   r'no route to host|failed to connect|connection (?:refused|reset)|' +
                   r'(?:connection|connect|read|request|operation) timed out', output, re.IGNORECASE) is not None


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
