#!/usr/bin/env python3
"""Fake camerad: publishes animated 1344x760 NV12 VisionIPC streams for road, wide, and cabin."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from msgq.visionipc import VisionIpcServer
from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.realtime import Ratekeeper
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.system.fake.state import STATE_DIR, VIDEO_SYNC_FILE, StateWatcher

WIDTH = 1344
HEIGHT = 760
RAW_FRAME_BYTES = WIDTH * HEIGHT * 3 // 2
STRIDE, Y_HEIGHT, _UV_HEIGHT, BUF_SIZE = get_nv12_info(WIDTH, HEIGHT)
UV_OFFSET = STRIDE * Y_HEIGHT
NUM_BUFFERS = 10
MEDIA_DIR = Path(os.environ.get("ASIUS_FAKE_MEDIA_DIR", "/data/fake-media"))
MEDIA_FILES = {
  "road": "fcamera.mp4",
  "wide": "ecamera.mp4",
  "cabin": "dcamera.mp4",
}

CAMERAS = [
  ("road", "narrowRoadCameraState", VisionStreamType.VISION_STREAM_NARROW_ROAD, (72, 148, 112)),
  ("wide", "wideRoadCameraState", VisionStreamType.VISION_STREAM_WIDE_ROAD, (78, 122, 144)),
  ("cabin", "cabinCameraState", VisionStreamType.VISION_STREAM_CABIN, (82, 136, 136)),
]

# Tiny 5x5 bitmap letters for camera labels in the top-left corner.
FONT: dict[str, list[str]] = {
  "A": [".###.", "#...#", "#####", "#...#", "#...#"],
  "C": [".####", "#....", "#....", "#....", ".####"],
  "D": ["####.", "#...#", "#...#", "#...#", "####."],
  "E": ["#####", "#....", "####.", "#....", "#####"],
  "F": ["#####", "#....", "####.", "#....", "#...."],
  "I": [".###.", "..#..", "..#..", "..#..", ".###."],
  "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#"],
  "O": [".###.", "#...#", "#...#", "#...#", ".###."],
  "R": ["####.", "#...#", "####.", "#.#..", "#..##"],
  "V": ["#...#", "#...#", "#...#", ".#.#.", "..#.."],
  "W": ["#...#", "#...#", "#.#.#", "##.##", "#...#"],
  " ": [".....", ".....", ".....", ".....", "....."],
}


def draw_text(y_plane: np.ndarray, text: str, x0: int, y0: int, scale: int = 8, value: int = 235) -> None:
  x = x0
  for ch in text.upper():
    glyph = FONT.get(ch, FONT[" "])
    for r, row in enumerate(glyph):
      for c, px in enumerate(row):
        if px == "#":
          y_plane[y0 + r * scale:y0 + (r + 1) * scale, x + c * scale:x + (c + 1) * scale] = value
    x += 6 * scale


def make_base_nv12(label: str, yuv_base: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
  y0, u0, v0 = yuv_base
  grad = np.linspace(max(16, y0 - 25), min(220, y0 + 45), HEIGHT, dtype=np.uint8)[:, None]
  y = np.broadcast_to(grad, (HEIGHT, WIDTH)).copy()
  # Subtle checkerboard blocks so motion and compression are easy to see.
  y[::80, :] = np.clip(y[::80, :].astype(np.int16) + 25, 0, 235).astype(np.uint8)
  y[:, ::80] = np.clip(y[:, ::80].astype(np.int16) + 25, 0, 235).astype(np.uint8)
  # Horizon band on road/wide cameras.
  if label in ("ROAD", "WIDE"):
    y[HEIGHT // 2 - 2:HEIGHT // 2 + 2, :] = 190
  draw_text(y, label, 48, 44, scale=10, value=240)
  uv = np.empty((HEIGHT // 2, WIDTH), dtype=np.uint8)
  uv[:, 0::2] = u0
  uv[:, 1::2] = v0
  return y, uv


def draw_face_indicator(y_plane: np.ndarray, present: bool) -> None:
  cx, cy = WIDTH // 2, HEIGHT // 2 + 20
  val = 230 if present else 55
  # Simple head outline and eyes.
  y_plane[cy - 110:cy - 102, cx - 80:cx + 80] = val
  y_plane[cy + 102:cy + 110, cx - 80:cx + 80] = val
  y_plane[cy - 110:cy + 110, cx - 80:cx - 72] = val
  y_plane[cy - 110:cy + 110, cx + 72:cx + 80] = val
  if present:
    y_plane[cy - 36:cy - 14, cx - 42:cx - 18] = val
    y_plane[cy - 36:cy - 14, cx + 18:cx + 42] = val
    y_plane[cy + 40:cy + 50, cx - 36:cx + 36] = val
  draw_text(y_plane, "FACE ON" if present else "NO FACE", cx - 120, cy + 130, scale=6, value=val)


class VideoLooper:
  """Decodes a looping MP4 file to raw 1344x760 NV12 frames via ffmpeg."""

  def __init__(self, path: Path) -> None:
    self.path = path
    self.proc: subprocess.Popen[bytes] | None = None
    self._ffmpeg = "/usr/local/venv/bin/ffmpeg" if os.path.exists("/usr/local/venv/bin/ffmpeg") else "ffmpeg"

  @property
  def available(self) -> bool:
    return self.path.is_file()

  def _start(self) -> None:
    self.close()
    cmd = [
      self._ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
      "-threads", "2",
      "-stream_loop", "-1",
      "-i", str(self.path),
      "-vf", f"scale={WIDTH}:{HEIGHT},format=nv12",
      "-f", "rawvideo", "-pix_fmt", "nv12", "-",
    ]
    self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=RAW_FRAME_BYTES * 2)

  def read_frame(self) -> bytes | None:
    if not self.available:
      return None
    for _ in range(2):
      if self.proc is None or self.proc.poll() is not None or self.proc.stdout is None:
        self._start()
      assert self.proc is not None and self.proc.stdout is not None
      buf = bytearray(RAW_FRAME_BYTES)
      view = memoryview(buf)
      got = 0
      while got < RAW_FRAME_BYTES:
        chunk = self.proc.stdout.read(RAW_FRAME_BYTES - got)
        if not chunk:
          break
        view[got:got + len(chunk)] = chunk
        got += len(chunk)
      if got == RAW_FRAME_BYTES:
        return bytes(buf)
      self.close()
    return None

  def close(self) -> None:
    if self.proc is None:
      return
    try:
      if self.proc.stdout is not None:
        self.proc.stdout.close()
    except Exception:
      pass
    try:
      self.proc.kill()
      self.proc.wait(timeout=1.0)
    except Exception:
      pass
    self.proc = None


def _write_video_sync(offset: int) -> None:
  try:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_SYNC_FILE.write_text(f"{offset}\n", encoding="utf-8")
  except OSError:
    pass


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  pm = messaging.PubMaster([msg_name for _, msg_name, _, _ in CAMERAS])
  server = VisionIpcServer("camerad")
  for _, _, stream_type, _ in CAMERAS:
    server.create_buffers_with_sizes(stream_type, NUM_BUFFERS, WIDTH, HEIGHT, BUF_SIZE, STRIDE, UV_OFFSET)
  server.start_listener()

  bases = {
    name: make_base_nv12("DRIVER" if name == "cabin" else name.upper(), yuv)
    for name, _, _, yuv in CAMERAS
  }
  black_buf = np.zeros(BUF_SIZE, dtype=np.uint8)
  black_buf[UV_OFFSET:UV_OFFSET + STRIDE * (HEIGHT // 2)] = 128
  black_bytes = black_buf.tobytes()

  work_buf = np.zeros(BUF_SIZE, dtype=np.uint8)
  work_y = work_buf[:UV_OFFSET].reshape((Y_HEIGHT, STRIDE))
  work_uv = work_buf[UV_OFFSET:UV_OFFSET + STRIDE * (HEIGHT // 2)].reshape((HEIGHT // 2, STRIDE))
  work_uv[:, :] = 128
  frozen_bytes: dict[str, bytes] = {}
  loopers = {name: VideoLooper(MEDIA_DIR / MEDIA_FILES[name]) for name, _, _, _ in CAMERAS}
  watcher = StateWatcher()
  rk = Ratekeeper(20, print_delay_threshold=None)
  frame_id = 0
  was_playing_video = False
  _write_video_sync(0)
  identity_transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

  try:
    while not done:
      now = time.monotonic()
      st = watcher.get(now)
      cam_cfg = st["camera"]
      drv_cfg = st["driver"]
      panda_cfg = st["panda"]
      if not cam_cfg["enabled"]:
        rk.keep_time()
        continue

      onroad = bool(panda_cfg["connected"] and (panda_cfg["ignition_line"] or panda_cfg["ignition_can"]))
      mode = cam_cfg["mode"]
      playing_video = mode == "video" and onroad
      if playing_video and not was_playing_video:
        _write_video_sync(frame_id)
      if mode != "video" or (not onroad and was_playing_video):
        for looper in loopers.values():
          looper.close()
      was_playing_video = playing_video
      dropped = set(cam_cfg.get("dropped") or [])
      brightness = max(0, min(255, int(cam_cfg.get("brightness", 120))))
      ts_ns = time.monotonic_ns()
      bar_x = (frame_id * 16) % (WIDTH - 24)

      for name, msg_name, stream_type, _ in CAMERAS:
        if name in dropped:
          continue
        payload: bytes | memoryview | None = None
        if mode == "black":
          payload = black_bytes
        elif mode == "frozen" and name in frozen_bytes:
          payload = frozen_bytes[name]
        elif mode == "video":
          if not onroad and name in frozen_bytes:
            payload = frozen_bytes[name]
          else:
            raw = loopers[name].read_frame()
            if raw is not None:
              src = np.frombuffer(raw, dtype=np.uint8)
              np.copyto(work_y[:HEIGHT, :WIDTH], src[:WIDTH * HEIGHT].reshape((HEIGHT, WIDTH)))
              np.copyto(work_uv[:HEIGHT // 2, :WIDTH], src[WIDTH * HEIGHT:].reshape((HEIGHT // 2, WIDTH)))
              payload = work_buf.tobytes()
              frozen_bytes[name] = payload
            if not onroad:
              loopers[name].close()

        if payload is None:
          base_y, base_uv = bases[name]
          y_view = work_y[:HEIGHT, :WIDTH]
          np.copyto(y_view, base_y)
          np.copyto(work_uv[:HEIGHT // 2, :WIDTH], base_uv)
          y_view[:, bar_x:bar_x + 20] = 235
          for bit in range(16):
            bx = 48 + bit * 28
            y_view[HEIGHT - 44:HEIGHT - 20, bx:bx + 20] = 240 if ((frame_id >> bit) & 1) else 32
          if name == "cabin":
            draw_face_indicator(y_view, bool(drv_cfg.get("face_detected", True)))
          payload = work_buf.tobytes()
          frozen_bytes[name] = payload

        server.send(stream_type, payload, frame_id, ts_ns, ts_ns)
        msg = messaging.new_message(msg_name, valid=True)
        fd = getattr(msg, msg_name)
        fd.frameId = frame_id
        fd.timestampSof = ts_ns
        fd.timestampEof = ts_ns
        fd.transform = identity_transform
        fd.gain = 1.0
        fd.sensor = "os04c10"
        fd.exposureValPercent = brightness / 255.0
        pm.send(msg_name, msg)

      frame_id += 1
      rk.keep_time()
  finally:
    for looper in loopers.values():
      looper.close()


if __name__ == "__main__":
  main()
