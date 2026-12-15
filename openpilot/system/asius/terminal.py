import base64
import contextlib
import fcntl
import os
import pty
import pwd
import select
import signal
import struct
import subprocess
import termios
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Callable


from openpilot.common.params import Params
from openpilot.system.asius.access_policy import require_ignition_off


MAX_INPUT_BYTES = 16 * 1024
SESSION_TIMEOUT_SECONDS = 30 * 60
Send = Callable[[str, dict[str, Any]], None]


@dataclass
class TerminalSession:
  id: str
  fd: int
  process: subprocess.Popen
  timeout: threading.Timer
  fd_lock: threading.Lock = field(default_factory=threading.Lock)
  closed: bool = False


def _size(value: Any, default: int) -> int:
  try:
    return max(1, min(500, int(value)))
  except (TypeError, ValueError):
    return default


class TerminalManager:
  def __init__(self, send: Send, params=None):
    self.send = send
    self.params = params if params is not None else Params()
    self.sessions: dict[str, TerminalSession] = {}
    self.lock = threading.Lock()

  def _send(self, peer: str, session_id: str, action: str, **payload: Any) -> None:
    self.send(peer, {"type": "event", "name": "terminal", "payload": {"action": action, "sessionId": session_id, **payload}})

  def _spawn(self, cols: Any, rows: Any) -> tuple[int, subprocess.Popen]:
    account = pwd.getpwnam("comma") if os.geteuid() == 0 else pwd.getpwuid(os.geteuid())
    shell = account.pw_shell if os.path.exists(account.pw_shell) else "/bin/bash"
    env = {**os.environ, "HOME": account.pw_dir, "LOGNAME": account.pw_name, "SHELL": shell, "TERM": "xterm-256color", "USER": account.pw_name}
    master_fd, slave_fd = pty.openpty()
    os.set_blocking(master_fd, False)
    fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", _size(rows, 24), _size(cols, 80), 0, 0))
    try:
      process = subprocess.Popen(
        [shell, "-l"],
        cwd=account.pw_dir,
        env=env,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
        start_new_session=True,
        user=account.pw_uid if os.geteuid() == 0 else None,
        group=account.pw_gid if os.geteuid() == 0 else None,
      )
      return master_fd, process
    except Exception:
      os.close(master_fd)
      raise
    finally:
      os.close(slave_fd)

  def _close(self, peer: str, session: TerminalSession, *, notify: bool = True) -> None:
    with self.lock:
      if self.sessions.get(peer) is not session:
        return
      self.sessions.pop(peer)
    session.timeout.cancel()
    with session.fd_lock:
      if not session.closed:
        session.closed = True
        with contextlib.suppress(OSError):
          os.close(session.fd)
    if session.process.poll() is None:
      with contextlib.suppress(ProcessLookupError):
        os.killpg(session.process.pid, signal.SIGTERM)
      try:
        session.process.wait(timeout=1)
      except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
          os.killpg(session.process.pid, signal.SIGKILL)
        session.process.wait(timeout=1)
    if notify:
      self._send(peer, session.id, "closed", exitCode=session.process.poll())

  def close_peer(self, peer: str) -> None:
    with self.lock:
      session = self.sessions.get(peer)
    if session is not None:
      self._close(peer, session, notify=False)

  def close_all(self) -> None:
    with self.lock:
      items = list(self.sessions.items())
    for peer, session in items:
      self._close(peer, session, notify=False)

  def _read(self, peer: str, session: TerminalSession) -> None:
    try:
      while self.params.get_bool("AppTerminalEnabled"):
        if session.closed or not select.select([session.fd], [], [], 0.25)[0]:
          if session.closed:
            break
          continue
        with session.fd_lock:
          if session.closed:
            break
          try:
            data = os.read(session.fd, 4096)
          except BlockingIOError:
            continue
        if not data:
          break
        self._send(peer, session.id, "data", data=base64.b64encode(data).decode())
    except (OSError, ValueError):
      pass  # PTYs raise EIO when the child exits. select raises when _close closes the fd.
    finally:
      self._close(peer, session)

  def _open(self, peer: str, session_id: str, cols: Any, rows: Any) -> None:
    with self.lock:
      if peer in self.sessions:
        raise ValueError("terminal session limit reached")
      if not self.params.get_bool("AppTerminalEnabled"):
        require_ignition_off()
      fd, process = self._spawn(cols, rows)
      try:
        self.params.put_bool("AppTerminalEnabled", True, block=True)
      except Exception:
        with contextlib.suppress(OSError):
          os.close(fd)
        with contextlib.suppress(ProcessLookupError):
          os.killpg(process.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
          process.wait(timeout=1)
        raise
      session = TerminalSession(session_id, fd, process, threading.Timer(SESSION_TIMEOUT_SECONDS, lambda: self._close(peer, session)))
      session.timeout.daemon = True
      self.sessions[peer] = session
    session.timeout.start()
    self._send(peer, session_id, "opened")
    threading.Thread(target=self._read, args=(peer, session), name=f"relayd_terminal_{session_id}", daemon=True).start()

  def handle(self, peer: str, payload: Any) -> None:
    if not isinstance(payload, dict):
      raise ValueError("terminal payload must be an object")
    action, session_id = payload.get("action"), payload.get("sessionId")
    if not isinstance(session_id, str) or not 1 <= len(session_id) <= 64 or not all(c.isalnum() or c in "_-" for c in session_id):
      raise ValueError("invalid terminal session ID")

    try:
      if action == "open":
        return self._open(peer, session_id, payload.get("cols"), payload.get("rows"))
      with self.lock:
        session = self.sessions.get(peer)
      if session is None or session.id != session_id:
        raise ValueError("terminal session not found")
      if action != "close" and not self.params.get_bool("AppTerminalEnabled"):
        self._close(peer, session)
        raise PermissionError("App terminal permission was reset. Open it again with ignition off.")
      if action == "input":
        encoded = payload.get("data")
        if not isinstance(encoded, str) or len(encoded) > MAX_INPUT_BYTES * 2:
          raise ValueError("invalid terminal input")
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_INPUT_BYTES:
          raise ValueError("terminal input is too large")
        view = memoryview(data)
        deadline = time.monotonic() + 1.0
        while view:
          with session.fd_lock:
            if session.closed:
              raise ValueError("terminal session closed")
            try:
              written = os.write(session.fd, view)
              view = view[written:]
              continue
            except BlockingIOError:
              remaining = deadline - time.monotonic()
              if remaining <= 0:
                raise TimeoutError("terminal input buffer is full") from None
              select.select([], [session.fd], [], min(0.05, remaining))
      elif action == "resize":
        with session.fd_lock:
          if session.closed:
            raise ValueError("terminal session closed")
          fcntl.ioctl(session.fd, termios.TIOCSWINSZ, struct.pack("HHHH", _size(payload.get("rows"), 24), _size(payload.get("cols"), 80), 0, 0))
      elif action == "close":
        self._close(peer, session)
      else:
        raise ValueError("unknown terminal action")
    except Exception as error:
      self._send(peer, session_id, "error", error=str(error))
