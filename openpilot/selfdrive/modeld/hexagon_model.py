"""The models on the Hexagon DSP, with the interfaces of the GPU models in modeld and dmonitoringmodeld."""
import fcntl
import os
import struct
import time
from collections.abc import Callable, Mapping

import numpy as np

from msgq.visionipc import VisionBuf
from openpilot.common.transformations.model import DM_INPUT_SIZE, MEDMODEL_INPUT_SIZE
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.dragon_backend import npu_model
from openpilot.selfdrive.modeld.helpers import MODELS_DIR
from openpilot.selfdrive.modeld.hexagond import DRIVING, MONITORING, HexagonClient
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

DMA_BUF_SYNC = 0x40086200
SYNC_READ, SYNC_END = 1, 4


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
    # The model input has four luma planes, (y, x) offsets (0, 0), (1, 0), (0, 1), (1, 1), then U and V.
    grid = np.stack(np.meshgrid(np.arange(w // 2), np.arange(h // 2))).astype(np.float32)
    self.luma = np.stack([grid * 2 + np.array(o, np.float32)[:, None, None] for o in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
    self.chroma = grid
    self.addresses = np.empty((6, h // 2, w // 2), np.intp)

  @staticmethod
  def source(m, grid, width, height):
    x, y = grid
    scale = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    return [np.clip(np.rint((row[0] * x + row[1] * y + row[2]) / scale), 0, size - 1).astype(np.intp)
            for row, size in ((m[0], width), (m[1], height))]

  def calibrate(self, transform):
    m = transform.astype(np.float32)
    x, y = self.source(m, self.luma, self.width, self.height)
    self.addresses[:4] = y * self.stride + x
    x, y = self.source(m * np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32), self.chroma, self.width // 2, self.height // 2)
    self.addresses[4] = self.stride * (self.y_height + y) + 2 * x
    self.addresses[5] = self.addresses[4] + 1

  def run(self, frame: VisionBuf | np.ndarray, transform: np.ndarray, out: np.ndarray) -> None:
    if self.transform != (key := transform.tobytes()):
      self.calibrate(transform)
      self.transform = key
    with ReadableFrame(frame) as data:
      np.take(data[:self.size], self.addresses, out=out, mode='clip')


class HexagonModelState:
  chestnut = False
  vision_input_names = ('img', 'big_img')

  def __init__(self, cam_w: int, cam_h: int):
    _, info = npu_model(MODELS_DIR, 'driving')
    self.output_slices = {name: slice(*limits) for name, limits in info['output_slices'].items()}
    self.samplers = [CameraSampler(cam_w, cam_h) for _ in self.vision_input_names]
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.parser = Parser()
    self.model = HexagonClient('driving', DRIVING, info['model_sha256'])
    self.views = self.model.views

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    for sampler, name, pixels in zip(self.samplers, self.vision_input_names, self.views['pixels'], strict=True):
      sampler.run(bufs[name], transforms[name], pixels)

    # Model decides when action is completed, so desire input is just a pulse triggered on rising edge
    inputs['desire_pulse'][0] = 0
    self.views['desire'][:] = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    self.prev_desire[:] = inputs['desire_pulse']
    for name in ('traffic_convention', 'action_t'):
      self.views[name][:] = inputs[name]

    self.model.run()
    if after_enqueue is not None:
      after_enqueue()
    output = self.views['out'].copy()
    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')
    outputs = self.parser.parse_outputs({name: output[np.newaxis, limits] for name, limits in self.output_slices.items()})
    if os.getenv('SEND_RAW_PRED'):
      outputs['raw_pred'] = output
    return outputs


class HexagonMonitoringState:
  """The DSP scales the camera image. The transform must only scale and shift it."""
  def __init__(self, cam_w: int, cam_h: int):
    _, info = npu_model(MODELS_DIR, 'monitoring')
    self.output_slices = {name: slice(*limits) for name, limits in info['output_slices'].items()}
    self.width, self.height, self.stride = cam_w, cam_h, get_nv12_info(cam_w, cam_h)[0]
    self.transform: bytes | None = None
    self.lines = slice(0)
    self.model = HexagonClient('monitoring', MONITORING, info['model_sha256'])
    self.views = self.model.views

  def calibrate(self, transform: np.ndarray) -> None:
    # Nearest pixel, as in tinygrad's compile_warp.py
    m = transform.astype(np.float32)
    if m[0, 1] or m[1, 0] or m[2, 0] or m[2, 1]:
      raise ValueError('The driver camera transform has a rotation')
    columns, rows = (np.rint((m[i, i] * np.arange(size, dtype=np.float32) + m[i, 2]) / m[2, 2]).astype(np.int32) for i, size in enumerate(DM_INPUT_SIZE))
    inside = (rows >= 0) & (rows < self.height)
    self.lines = slice(rows[inside].min(), rows[inside].max() + 1)
    v = self.views
    if columns.min() < 0 or columns.max() >= self.width or self.width > v['pixels'].shape[1] or self.lines.stop - self.lines.start > len(v['pixels']):
      raise ValueError('The driver camera has an unsupported size')
    v['rows'][:] = np.where(inside, rows - self.lines.start, -1)
    columns = np.pad(columns, (0, v['columns'].size - columns.size), mode='edge').reshape(v['columns'].shape)
    v['base'][:] = np.minimum(columns[:, 0], v['pixels'].shape[1] - 128)
    offsets = columns - v['base'][:, None]
    if offsets.max() > 127:
      raise ValueError('The driver camera image is too large for the model')
    v['columns'][:], v['stride'][0] = offsets, v['pixels'].shape[1]

  def run(self, buf: VisionBuf | np.ndarray, calib: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    if self.transform != (key := transform.tobytes()):
      self.calibrate(transform)
      self.transform = key
    self.views['calib'][:] = calib
    with ReadableFrame(buf) as data:
      image = data[:self.height * self.stride].reshape(self.height, self.stride)[self.lines, :self.width]
      np.copyto(self.views['pixels'][:len(image), :self.width], image)
    self.model.run()
    output = self.views['out'].copy()
    if not np.all(np.isfinite(output)):
      raise RuntimeError('model output not finite')
    return output, time.perf_counter() - start
