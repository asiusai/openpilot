"""The big driving model on the Hexagon DSP: pre-compiled in LFS (compile_dsp.py)."""
import base64
import ctypes
import os
import pickle
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from typing import Any, cast
import numpy as np
from tinygrad import Context, Device, Tensor
from tinygrad.dtype import _to_np_dtype

from msgq.visionipc import VisionBuf
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

MODELS_DIR = Path(__file__).resolve().parent / 'models'


def _load_camera_sampler():
  lib_path = Path(__file__).resolve().parent / 'libcamera_sampler.so'
  if not lib_path.is_file():
    return None
  try:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.gather_nv12_6ch
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = None
    return fn
  except OSError:
    return None


_GATHER_NV12_6CH = _load_camera_sampler()


def model_path(name: str) -> Path:
  return MODELS_DIR / f'{name}_tinygrad.safetensors'


def load_model(name: str) -> dict[str, Any]:
  file = model_path(name)
  if not file.is_file() or file.stat().st_size <= 1024:
    raise FileNotFoundError(f'{file} missing or LFS pointer; run ./tools/lfs.sh pull')
  with Context(DEV='DSP'):
    from tinygrad_repo.examples.openpilot.helpers import load_artifact, retarget
    artifact = load_artifact(str(file))
    for key in ('run', 'reset', 'prepare_next'):
      if key in artifact:
        retarget(artifact[key])
    return artifact


class DSPModel:
  """The jits of a compiled model, its input and output buffers, and host views of them"""
  def __init__(self, name: str):
    self.jits = load_model(name)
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


class CameraSampler:
  """Nearest-neighbor warp of an NV12 frame, as in tinygrad's compile_warp.py. The addresses change only with the calibration."""
  def __init__(self, width, height):
    self.width, self.height = width, height
    self.stride, self.y_height, self.uv_height, _ = get_nv12_info(width, height)
    self.size = self.stride * (self.y_height + self.uv_height)
    self.transform: np.ndarray | None = None
    w, h = MEDMODEL_INPUT_SIZE
    self.plane_len = (h // 2) * (w // 2)
    self.columns, self.rows = np.arange(w // 2, dtype=np.float32), np.arange(h // 2, dtype=np.float32)
    self.y_idx = np.empty((h // 2, w // 2, 4), np.uint32)
    self.uv_idx = np.empty((h // 2, w // 2), np.uint32)
    self._y_ptr = self.y_idx.ctypes.data
    self._uv_ptr = self.uv_idx.ctypes.data
    self._fallback_addresses: np.ndarray | None = None
    assert self.size < 1 << 24
    self.work = [np.empty((h // 2, w // 2), np.float32) for _ in range(3)]

  def source(self, m, x, y, width, height):
    scale, xs, ys = self.work
    np.add.outer(np.multiply(y, m[2, 1]), np.multiply(x, m[2, 0]), out=scale)
    scale += m[2, 2]
    for row, size, out in ((m[0], width, xs), (m[1], height, ys)):
      np.add.outer(np.multiply(y, row[1]), np.multiply(x, row[0]), out=out)
      out += row[2]
      if np.any(scale == 0):
        np.divide(out, scale, out=out, where=scale != 0)
      else:
        out /= scale
      np.rint(out, out=out)
      np.clip(out, np.float32(0), np.float32(size - 1), out=out)
    return xs, ys

  def calibrate(self, transform):
    m = transform.astype(np.float32, copy=False)
    for plane, (dx, dy) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
      x, y = self.source(m, self.columns * 2 + dx, self.rows * 2 + dy, self.width, self.height)
      y *= self.stride
      y += x
      self.y_idx[:, :, plane] = y
    x, y = self.source(m * np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32), self.columns, self.rows, self.width // 2, self.height // 2)
    y += self.y_height
    y *= self.stride
    y += x
    y += x
    self.uv_idx[:] = y
    assert int(self.y_idx.max()) < self.size and int(self.uv_idx.max()) + 1 < self.size
    self._fallback_addresses = None

  def _addresses(self) -> np.ndarray:
    if self._fallback_addresses is None:
      a = np.empty((6, *self.uv_idx.shape), np.intp)
      a[:4] = np.moveaxis(self.y_idx, -1, 0)
      a[4] = self.uv_idx
      np.add(a[4], 1, out=a[5])
      self._fallback_addresses = a
    return self._fallback_addresses

  def run(self, frame: VisionBuf | np.ndarray, transform: np.ndarray, out: np.ndarray) -> None:
    if self.transform is None or not np.array_equal(transform, self.transform):
      self.calibrate(transform)
      self.transform = transform.copy()
    # camerad owns VISIONBUF_SYNC_FROM_DEVICE before vipc_server->send(), so frames are CPU-coherent here.
    # Do not cache frame pointers across calls: VisionIpcClient.connect() remaps buffers in-place on reconnect.
    if isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.flags.c_contiguous:
      data = frame.ravel()
    else:
      data = np.frombuffer(frame.data, np.uint8)
    if (_GATHER_NV12_6CH is not None and data.size >= self.size and
        out.dtype == np.uint8 and out.flags.c_contiguous and out.size == 6 * self.plane_len):
      _GATHER_NV12_6CH(data.ctypes.data, self._y_ptr, self._uv_ptr, out.ctypes.data, self.plane_len)
    else:
      np.take(data[:self.size], self._addresses(), out=out, mode='clip')


class HexagonModelState:
  """The big driving model on the Hexagon DSP via tinygrad."""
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
    self.desire = np.empty(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.desire_mask = np.empty(ModelConstants.DESIRE_LEN, dtype=np.bool_)
    self.parser = Parser()

    self._prep_go = threading.Event()
    self._prep_done = threading.Event()
    self._prep_done.set()
    self._prep_err: BaseException | None = None
    self._prep_stop = False
    self._prep_thread = threading.Thread(target=self._prep_loop, daemon=True)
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
    self._prep_done.wait(timeout=2.0)
    self._prep_stop = True
    self._prep_go.set()
    self._prep_thread.join(timeout=2.0)

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    for sampler, name, pixels in zip(self.samplers, self.vision_input_names, self.pixels, strict=True):
      sampler.run(bufs[name], transforms[name], pixels)

    inputs['desire_pulse'][0] = 0
    np.subtract(inputs['desire_pulse'], self.prev_desire, out=self.desire)
    np.greater(self.desire, .99, out=self.desire_mask)
    self.desire.fill(0)
    np.copyto(self.desire, inputs['desire_pulse'], where=self.desire_mask)
    self.prev_desire[:] = inputs['desire_pulse']
    self.controls[:8] = self.desire
    self.controls[8:10] = inputs['traffic_convention']
    self.controls[10:12] = inputs['action_t']

    self._prep_done.wait()
    if self._prep_err is not None:
      raise self._prep_err
    output = self.model.run().copy()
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


def stop_on_signal(_signum, _frame):
  raise KeyboardInterrupt


def finalize_devices() -> None:
  import contextlib
  for dev in tuple(Device._opened_devices.values()):
    with contextlib.suppress(Exception):
      dev.finalize()
