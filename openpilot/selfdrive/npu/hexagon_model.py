"""The driving and driver monitoring models on the Hexagon DSP: tinygrad jits that the build compiles on the device."""
import base64
import concurrent.futures
import fcntl
import hashlib
import os
import pickle
import struct
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from tinygrad import Context, Device, Tensor
from tinygrad.dtype import _to_np_dtype

from msgq.visionipc import VisionBuf
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.model import DM_INPUT_SIZE, MEDMODEL_INPUT_SIZE
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.parallax.vision.taps import CHECKPOINT, WIDTH
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

DMA_BUF_SYNC = 0x40086200
SYNC_READ, SYNC_END = 1, 4
MODELS = Path(__file__).resolve().parent / 'models'
PARALLAX_TAPS_PATH = MODELS / 'parallax_taps.npz'
PARALLAX_TAPS_SHA256 = '8a5253b85dd378b8ab3e0f0aeb27a9002b8428b3f61f14b7935dccfea926fe37'


class DSPModel:
  """The jits of a compiled model, its input and output buffers, and host views of them"""
  def __init__(self, name: str):
    file = MODELS / f'{name}_tinygrad.pkl'
    if not file.is_file():
      raise FileNotFoundError(f'{file} missing; run scons to compile NPU models')
    with Context(DEV='DSP'):
      from tinygrad_repo.examples.openpilot.helpers import load_pickle
      self.jits = load_pickle(str(file), out_of_band=True)
    self.output_slices = pickle.loads(base64.b64decode(self.jits['metadata']['metadata']['output_slices']))
    self.buffers = {k: Tensor(np.zeros(shape, dtype), device=device).realize() for k, (shape, dtype, device) in self.jits['input_specs'].items()}
    self.outputs = {k: Tensor(np.zeros(shape, dtype), device=device).realize() for k, (shape, dtype, device) in self.jits['output_specs'].items()}
    dev = self.outputs['outputs'].device
    assert isinstance(dev, str)
    self.device = Device[dev]
    self.inputs = {k: self.host(t) for k, t in self.buffers.items()}
    self.output_views = {k: self.host(t) for k, t in self.outputs.items()}
    self.output = self.output_views['outputs']
    if 'reset' in self.jits:
      self.reset()

  @staticmethod
  def host(t: Tensor) -> np.ndarray:
    buf = cast(Any, t.uop.buffer)
    return np.frombuffer(buf.as_memoryview(allow_zero_copy=True), _to_np_dtype(t.dtype))

  def _call(self, name: str, *args, **kwargs) -> None:
    self.jits[name](*args, **kwargs)
    self.device.synchronize()

  def reset(self) -> None:
    self._call('reset')

  def prepare_next(self) -> None:
    self._call('prepare_next')

  def run(self) -> np.ndarray:
    self._call('run', output_buffers=self.outputs, **self.buffers)
    return self.output


class ReadableFrame:
  """The bytes of a camera frame. The CPU cache needs a message before and after the read."""
  def __init__(self, frame: VisionBuf | np.ndarray):
    self.data, self.fd = frame.data, getattr(frame, 'fd', -1)

  def __enter__(self) -> np.ndarray:
    if self.fd >= 0:
      fcntl.ioctl(self.fd, DMA_BUF_SYNC, struct.pack('Q', SYNC_READ))
    return np.frombuffer(self.data, np.uint8)

  def __exit__(self, *_) -> None:
    if self.fd >= 0:
      fcntl.ioctl(self.fd, DMA_BUF_SYNC, struct.pack('Q', SYNC_READ | SYNC_END))


class CameraSampler:
  """Nearest-neighbor warp of an NV12 frame, as in tinygrad's compile_warp.py. The addresses change only with the calibration."""
  def __init__(self, width, height):
    self.width, self.height = width, height
    self.stride, self.y_height, self.uv_height, _ = get_nv12_info(width, height)
    self.size = self.stride * (self.y_height + self.uv_height)
    self.transform: bytes | None = None
    w, h = MEDMODEL_INPUT_SIZE
    self.columns, self.rows = np.arange(w // 2, dtype=np.float32), np.arange(h // 2, dtype=np.float32)
    self.addresses = np.empty((6, h // 2, w // 2), np.intp)
    assert self.size < 1 << 24
    self.work = [np.empty((h // 2, w // 2), np.float32) for _ in range(3)]

  def source(self, m, x, y, width, height):
    scale, xs, ys = self.work
    np.add.outer(np.multiply(y, m[2, 1]), np.multiply(x, m[2, 0]), out=scale)
    scale += m[2, 2]
    for row, size, out in ((m[0], width, xs), (m[1], height, ys)):
      np.add.outer(np.multiply(y, row[1]), np.multiply(x, row[0]), out=out)
      out += row[2]
      out /= scale
      np.rint(out, out=out)
      np.clip(out, np.float32(0), np.float32(size - 1), out=out)
    return xs, ys

  def calibrate(self, transform):
    m, a = transform.astype(np.float32), self.addresses
    for plane, (dx, dy) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
      x, y = self.source(m, self.columns * 2 + dx, self.rows * 2 + dy, self.width, self.height)
      y *= self.stride
      y += x
      a[plane] = y
    x, y = self.source(m * np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32), self.columns, self.rows, self.width // 2, self.height // 2)
    y += self.y_height
    y *= self.stride
    y += x
    y += x
    a[4] = y
    np.add(a[4], 1, out=a[5])

  def run(self, frame: VisionBuf | np.ndarray, transform: np.ndarray, out: np.ndarray) -> None:
    if self.transform != (key := transform.tobytes()):
      self.calibrate(transform)
      self.transform = key
    with ReadableFrame(frame) as data:
      np.take(data[:self.size], self.addresses, out=out, mode='clip')


def _load_parallax_taps() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
  if not PARALLAX_TAPS_PATH.is_file():
    return None
  with PARALLAX_TAPS_PATH.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != PARALLAX_TAPS_SHA256:
      raise ValueError('Parallax NPU taps failed SHA-256 verification')
  with np.load(PARALLAX_TAPS_PATH, allow_pickle=False) as z:
    return (np.ascontiguousarray(z['W_eff'], dtype=np.float32),
            np.ascontiguousarray(z['b_eff'], dtype=np.float32),
            np.ascontiguousarray(z['feature_step'], dtype=np.float32))


def unpack_early_int16(early_raw: np.ndarray) -> np.ndarray:
  """HMX tile layout (4 site tiles, 32 chan tiles, 16 site pairs, 32 chans, 2 parity) -> (128, 1024) int16."""
  return early_raw.reshape(4, 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(128, 1024)


def unpack_visual_int16(visual_raw: np.ndarray) -> np.ndarray:
  """HMX tile layout (16 chan tiles, 16 site pairs, 32 chans, 2 parity) -> (32, 512) int16."""
  return visual_raw.reshape(16, 16, 32, 2).transpose(1, 3, 0, 2).reshape(32, 512)


def build_parallax_row(outputs: np.ndarray, early_raw: np.ndarray, visual_raw: np.ndarray, off_summary: np.ndarray,
                       w_eff: np.ndarray, b_eff: np.ndarray, feature_step: np.ndarray,
                       out_row: np.ndarray | None = None) -> np.ndarray:
  """Assemble the 22,040-float Parallax row from DSP outputs."""
  row = np.zeros(WIDTH, dtype=np.float32) if out_row is None else out_row
  row[:2066] = outputs
  vis = unpack_visual_int16(visual_raw).astype(np.float32) * feature_step
  row[2066:18450] = vis.ravel()
  early = (unpack_early_int16(early_raw).astype(np.float32) @ w_eff + b_eff).astype(np.float16).astype(np.float32)
  row[18456:21528] = early.ravel()
  row[21528:22040] = off_summary
  return row


class HexagonModelState:
  """The big driving model (Springbock + Parallax taps) on the Hexagon DSP via tinygrad."""
  big = True
  chestnut = False
  vision_input_names = ('img', 'big_img')

  def __init__(self, cam_w: int, cam_h: int):
    self.model = DSPModel('big')
    cloudlog.info('driving model on the NPU: big (tinygrad DSP)')
    w, h = MEDMODEL_INPUT_SIZE
    self.pixels = self.model.inputs['pixels'].reshape(len(self.vision_input_names), 6, h // 2, w // 2)
    self.controls = self.model.inputs['controls']
    self.output_slices = self.model.output_slices
    self.samplers = [CameraSampler(cam_w, cam_h) for _ in self.vision_input_names]
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.parser = Parser()

    self.parallax_runner = None
    self.parallax_row: np.ndarray | None = None
    self.checkpoint = ''
    self._taps: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    self._row_buf = np.zeros(WIDTH, dtype=np.float32)
    if {'early_raw', 'visual_raw', 'off_summary'} <= set(self.model.output_views):
      try:
        self._taps = _load_parallax_taps()
        if self._taps is not None:
          from openpilot.selfdrive.modeld.modeld import make_parallax_runner
          self.parallax_runner = make_parallax_runner()
          self.checkpoint = CHECKPOINT
      except Exception:
        cloudlog.exception('Parallax unavailable on Hexagon DSP, using stock Big outputs')
        self._taps = None
        self.parallax_runner = None

    self._bg_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    self._prep_go = threading.Event()
    self._prep_done = threading.Event()
    self._prep_done.set()
    self._prep_err: BaseException | None = None
    self._prep_stop = False
    self._prep_thread = threading.Thread(target=self._prep_loop, daemon=True)
    self._prep_thread.start()

  def reset_parallax(self) -> None:
    self.parallax_row = None
    if self.parallax_runner is not None:
      self.parallax_runner.reset()

  def _prep_loop(self) -> None:
    while self._prep_go.wait():
      self._prep_go.clear()
      if self._prep_stop:
        return
      try:
        self.model.prepare_next()
      except BaseException as e:
        self._prep_err = e
      finally:
        self._prep_done.set()

  def close(self) -> None:
    self._prep_done.wait(timeout=2.0)
    self._prep_stop = True
    self._prep_go.set()
    self._prep_thread.join(timeout=2.0)
    self._bg_executor.shutdown(wait=True)

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    for sampler, name, pixels in zip(self.samplers, self.vision_input_names, self.pixels, strict=True):
      sampler.run(bufs[name], transforms[name], pixels)

    inputs['desire_pulse'][0] = 0
    desire = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0).astype(np.float32)
    self.prev_desire[:] = inputs['desire_pulse']
    self.controls[:8] = desire
    self.controls[8:10] = inputs['traffic_convention']
    self.controls[10:12] = inputs['action_t']

    self._prep_done.wait()
    if self._prep_err is not None:
      raise self._prep_err

    # Overlap CPU after_enqueue (wide side strips, audio log-mel, V4 early forecast) with the ~30 ms Hexagon DSP run.
    # Join before build_parallax_row so only one thread enters BLAS at a time.
    bg_future = self._bg_executor.submit(after_enqueue) if after_enqueue is not None else None
    try:
      output = self.model.run().copy()
      if self._taps is not None:
        early_raw = self.model.output_views['early_raw'].copy()
        visual_raw = self.model.output_views['visual_raw'].copy()
        off_summary = self.model.output_views['off_summary'].copy()
    finally:
      if bg_future is not None:
        bg_future.result()

    self._prep_done.clear()
    self._prep_go.set()

    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')

    if self._taps is not None and self.parallax_runner is not None:
      w_eff, b_eff, feature_step = self._taps
      self.parallax_row = build_parallax_row(output, early_raw, visual_raw, off_summary,
                                             w_eff, b_eff, feature_step, self._row_buf)
    else:
      self.parallax_row = None

    outputs = self.parser.parse_outputs({name: output[np.newaxis, limits] for name, limits in self.output_slices.items()})
    if os.getenv('SEND_RAW_PRED'):
      outputs['raw_pred'] = output
    return outputs


class HexagonMonitoringState:
  """The DSP scales the camera image. The transform must only scale and shift it."""
  numpy_inputs = {'calib': np.zeros(3, np.float32)}

  def __init__(self, cam_w: int, cam_h: int):
    self.model = DSPModel('monitoring')
    self.output_slices = self.model.output_slices
    self.pixels = self.model.inputs['pixels'].reshape(760, 1408)
    cam = self.model.inputs['cam']
    self.columns = np.frombuffer(cam, np.uint8, 12 * 128, 0).reshape(12, 128)
    self.base = np.frombuffer(cam, np.int32, 12, 1536)
    self.rows = np.frombuffer(cam, np.int32, 960, 1584)
    self.cam_stride = np.frombuffer(cam, np.int32, 1, 5428)
    self.calib = np.frombuffer(cam, np.float32, 3, 5432)
    self.cam_stride[0] = 1408

    self.width, self.height, self.stride = cam_w, cam_h, get_nv12_info(cam_w, cam_h)[0]
    self.transform: bytes | None = None
    self.lines = slice(0)

  def calibrate(self, transform: np.ndarray) -> None:
    m = transform.astype(np.float32)
    if m[0, 1] or m[1, 0] or m[2, 0] or m[2, 1]:
      raise ValueError('The driver camera transform has a rotation')
    columns, rows = (np.rint((m[i, i] * np.arange(size, dtype=np.float32) + m[i, 2]) / m[2, 2]).astype(np.int32) for i, size in enumerate(DM_INPUT_SIZE))
    inside = (rows >= 0) & (rows < self.height)
    self.lines = slice(rows[inside].min(), rows[inside].max() + 1)
    if columns.min() < 0 or columns.max() >= self.width or self.width > self.pixels.shape[1] or self.lines.stop - self.lines.start > len(self.pixels):
      raise ValueError('The driver camera has an unsupported size')
    self.rows[:] = np.where(inside, rows - self.lines.start, -1)
    columns = np.pad(columns, (0, self.columns.size - columns.size), mode='edge').reshape(self.columns.shape)
    self.base[:] = np.minimum(columns[:, 0], self.pixels.shape[1] - 128)
    offsets = columns - self.base[:, None]
    if offsets.max() > 127:
      raise ValueError('The driver camera image is too large for the model')
    self.columns[:] = offsets
    self.cam_stride[0] = self.pixels.shape[1]

  def run(self, buf: VisionBuf | np.ndarray, calib: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    if self.transform != (key := transform.tobytes()):
      self.calibrate(transform)
      self.transform = key
    with ReadableFrame(buf) as data:
      image = data[:self.height * self.stride].reshape(self.height, self.stride)[self.lines, :self.width]
      np.copyto(self.pixels[:len(image), :self.width], image)
    self.calib[:] = calib
    output = self.model.run().copy()
    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')
    return output, time.perf_counter() - start
