"""The driving and driver monitoring models on the Hexagon DSP: tinygrad jits that the build compiles on the device (compile_dsp.py)."""
import base64
import fcntl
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
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

DMA_BUF_SYNC = 0x40086200
SYNC_READ, SYNC_END = 1, 4
MODELS = Path(__file__).resolve().parent / 'models'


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
    self.output = self.host(self.outputs['outputs'])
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


class HexagonModelState:
  """The k-model driving model on the Hexagon DSP via tinygrad."""
  chestnut = False
  vision_input_names = ('img', 'big_img')

  def __init__(self, cam_w: int, cam_h: int):
    self.model = DSPModel('kmodel')
    cloudlog.info('driving model on the NPU: kmodel (tinygrad DSP)')
    w, h = MEDMODEL_INPUT_SIZE
    self.pixels = self.model.inputs['pixels'].reshape(len(self.vision_input_names), 6, h // 2, w // 2)
    self.controls = self.model.inputs['controls']
    self.output_slices = self.model.output_slices
    self.input_shapes = {name: (shape, np.dtype(dtype)) for name, (shape, dtype, _) in self.model.jits['input_specs'].items()}
    self.model_metadata = dict(self.model.jits['metadata']['metadata'])
    self.has_map = 'nav_map' in self.model.inputs
    self.has_navigation = 'navigation' in self.model.inputs
    self.nav_distance_mode = str(self.model_metadata.get('nav_distance_mode', 'linear'))
    self.nav_include_destination = str(self.model_metadata.get('nav_include_destination', '0')) == '1'
    self.samplers = [CameraSampler(cam_w, cam_h) for _ in self.vision_input_names]
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.parser = Parser()

    self._has_prep = 'prepare_next' in self.model.jits
    self._prep_go = threading.Event()
    self._prep_done = threading.Event()
    self._prep_done.set()
    self._prep_err: BaseException | None = None
    self._prep_stop = False
    self._prep_thread = threading.Thread(target=self._prep_loop, daemon=True) if self._has_prep else None
    if self._prep_thread is not None:
      self._prep_thread.start()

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
    if self._prep_thread is None:
      return
    self._prep_done.wait(timeout=2.0)
    self._prep_stop = True
    self._prep_go.set()
    self._prep_thread.join(timeout=2.0)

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
    if self.has_map:
      nav_map = inputs.get('nav_map')
      if nav_map is not None:
        self.model.inputs['nav_map'][:] = nav_map.reshape(-1)
      else:
        self.model.inputs['nav_map'].fill(0.0)
    if self.has_navigation:
      navigation = inputs.get('navigation')
      if navigation is not None:
        self.model.inputs['navigation'][:] = navigation.reshape(-1)
      else:
        self.model.inputs['navigation'].fill(0.0)

    if self._has_prep:
      self._prep_done.wait()
      if self._prep_err is not None:
        raise self._prep_err
    output = self.model.run().copy()
    if self._has_prep:
      self._prep_done.clear()
      self._prep_go.set()

    if after_enqueue is not None:
      after_enqueue()
    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')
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
