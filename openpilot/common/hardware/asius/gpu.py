import os
import time
from pathlib import Path


# A new GPU client (a process that opens /dev/dri) is found within this time.
SCAN_SECONDS = 5.


def drm_fdinfo(proc: Path) -> list[Path]:
  """The fdinfo paths of all open /dev/dri files. This walks every file descriptor of every process."""
  paths = []
  for process in proc.iterdir():
    if not process.name.isdecimal():
      continue
    try:
      fds = list((process / "fd").iterdir())
    except (FileNotFoundError, ProcessLookupError, PermissionError):
      continue
    for fd in fds:
      try:
        if os.readlink(fd).startswith("/dev/dri/"):
          paths.append(process / "fdinfo" / fd.name)
      except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
  return paths


def gpu_clients(paths: list[Path]) -> tuple[dict[int, int], bool]:
  """Read MSM busy time in nanoseconds, counting each DRM client once. True when a file is gone."""
  clients: dict[int, int] = {}
  gone = False
  for path in paths:
    try:
      fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
    except (FileNotFoundError, ProcessLookupError):
      gone = True
      continue
    if fields.get("drm-driver", "").strip() != "msm":
      continue
    client = int(fields["drm-client-id"])
    busy, unit = fields["drm-engine-gpu"].split()
    if unit != "ns" or int(busy) < 0:
      raise ValueError("Invalid MSM busy-time counter")
    clients[client] = max(clients.get(client, 0), int(busy))
  return clients, gone


class GpuUsage:
  def __init__(self, proc: Path = Path("/proc")):
    self.proc = proc
    self.previous: dict[int, int] = {}
    self.time_ns: int | None = None
    self.paths: list[Path] = []
    self.next_scan = 0.

  def read(self) -> float:
    try:
      if time.monotonic() >= self.next_scan:
        self.paths = drm_fdinfo(self.proc)
        self.next_scan = time.monotonic() + SCAN_SECONDS
      clients, gone = gpu_clients(self.paths)
      if gone:
        # A client closed the device: drop its stale path. The busy time of the others stays valid.
        self.paths = drm_fdinfo(self.proc)
        self.next_scan = time.monotonic() + SCAN_SECONDS
        clients, _ = gpu_clients(self.paths)
    except (OSError, ValueError, KeyError):
      self.previous = {}
      self.time_ns = None
      return -1
    now = time.monotonic_ns()
    elapsed = now - self.time_ns if self.time_ns is not None else 0
    new_clients = clients.keys() - self.previous.keys()
    # DRM counters can briefly move backward. Keep their high-water marks.
    clients = {client: max(busy, self.previous.get(client, busy)) for client, busy in clients.items()}
    busy = sum(value - self.previous.get(client, value) for client, value in clients.items())
    self.previous, self.time_ns = clients, now
    if not clients:
      return 0
    if elapsed <= 0 or new_clients:
      return -1
    return min(100., 100. * busy / elapsed)
