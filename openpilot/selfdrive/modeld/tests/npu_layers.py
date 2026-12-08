#!/usr/bin/env python3
"""Compare every integer layer of both NPU models on a Dragon with the exact arithmetic in tinygrad's calibrate.py. Stop openpilot first."""
import importlib
import sys
from pathlib import Path

import numpy as np

from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.modeld import check_npu
from openpilot.selfdrive.modeld.check_npu import HEIGHT, WIDTH
from openpilot.selfdrive.modeld.dragon_backend import SOURCES, npu_model, npu_program
from openpilot.selfdrive.modeld.helpers import MODELS_DIR
from openpilot.selfdrive.modeld.hexagon_model import CameraSampler, HexagonMonitoringState
from openpilot.selfdrive.modeld.hexagond import Hexagon
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

sys.path.insert(0, str(Path(BASEDIR) / 'tinygrad_repo/examples/openpilot/hexagon'))
PADDED = {180: 192, 90: 96, 45: 48, 23: 24}        # the rows of some layers have unused sites


def untile(raw, shape):
  channels, height, width = shape
  padded = PADDED.get(width, width)
  tiles = (height * padded + 31) // 32
  codes = np.frombuffer(raw, np.uint16, tiles * channels * 32).reshape(tiles, channels // 32, 16, 32, 2)
  return codes.transpose(1, 3, 0, 2, 4).reshape(channels, tiles * 32)[:, :height * padded].reshape(channels, height, padded)[:, :, :width]


class LocalMonitoring(HexagonMonitoringState):
  """The client without hexagond"""
  def __init__(self, model):
    self.width, self.height, self.stride = WIDTH, HEIGHT, get_nv12_info(WIDTH, HEIGHT)[0]
    self.model, self.views, self.transform = model, model.views, None


def camera_frame(rng):
  """An NV12 frame with smooth shapes, weak colors and little noise. Other images can leave the calibrated ranges, where the DSP limits its sums."""
  stride, y_height, uv_height, size = get_nv12_info(WIDTH, HEIGHT)
  frame = np.full(size, 128, np.uint8)
  lines = frame[:stride * (y_height + uv_height)].reshape(-1, stride)
  y, x = np.mgrid[:HEIGHT, :WIDTH] / WIDTH
  waves = [np.sin(a * x + b * y + c) for a, b, c in rng.uniform(-20, 20, (6, 3))]
  lines[:HEIGHT, :WIDTH] = np.clip(90 + 15 * sum(waves) + rng.normal(0, 2, (HEIGHT, WIDTH)), 16, 235)
  lines[y_height:y_height + HEIGHT // 2, :WIDTH] = 128 + 4 * waves[0][::2]
  return frame


def compare(name, hexagon, rng):
  calibrate = importlib.import_module('calibrate')
  with np.load(MODELS_DIR / f'driving_npu/{name}-calibration.npz') as data:
    calibration = dict(data)
  graph = calibrate.Graph(name, MODELS_DIR / SOURCES[name], calibration['names'])
  integer, model, wanted = calibrate.integer(name, graph, calibration), getattr(hexagon, name), []
  model.start()
  if name == 'driving':
    images, transforms = np.empty((5, 2, 6, 128, 256), np.uint8), check_npu.driving_transforms().values()
    for camera, transform in enumerate(transforms):
      for image in images:
        CameraSampler(WIDTH, HEIGHT).run(camera_frame(rng), transform, image[camera])
    for image in images[:-1]:           # the model sees the first and the last of five frames
      model.views['pixels'][:] = image
      model.run()
    model.views['pixels'][:] = images[-1]
    pixels = np.stack([images[0], images[-1]], 1).reshape(1, 24, 128, 256)
  else:
    frame = camera_frame(rng)
    LocalMonitoring(model).run(frame, check_npu.RPY, check_npu.MONITORING_TRANSFORM)
    pixels = check_npu.monitoring_planes(frame)[None]
  integer.run(pixels, lambda layer, x: wanted.append((layer, x[0])))
  tensor, different = bytearray(2 << 20), 0
  for step, (layer, want) in enumerate(wanted, 1):
    model.run(step, tensor)
    have = untile(tensor, want.shape)
    if layer.endswith('.down') or layer == 'final':        # two outputs per channel, in another order
      want = want[np.arange(len(want)).reshape(-1, 32, 2).transpose(0, 2, 1).reshape(-1)]
    if wrong := np.count_nonzero(have != want):
      different += 1
      print(f'  {layer}: {wrong} of {want.size} values differ')
  print(f'{name}: {len(wanted)} steps, {different} different', flush=True)
  return different == 0


if __name__ == '__main__':
  files = (*npu_program(MODELS_DIR), *(npu_model(MODELS_DIR, name)[0] for name in SOURCES))
  dsp = Hexagon(*(path.read_bytes() for path in files))
  try:
    same = [compare(name, dsp, np.random.default_rng(1)) for name in SOURCES]
  finally:
    dsp.close()
  sys.exit(0 if all(same) else 1)
