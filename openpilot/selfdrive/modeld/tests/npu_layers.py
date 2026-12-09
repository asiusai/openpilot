#!/usr/bin/env python3
"""Compare the integer layers of the NPU models on a Dragon with their exact arithmetic. Stop openpilot first.

npu_layers.py: the small driving model and driver monitoring, with tinygrad's examples/openpilot/hexagon/calibrate.py.
npu_layers.py REFERENCE.npz: the big driving model with the file that hexagon/big/convert/reference.py made on a PC, and driver monitoring.
"""
import importlib
import sys
from pathlib import Path

import numpy as np

from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.modeld import check_npu
from openpilot.selfdrive.modeld.check_npu import HEIGHT, WIDTH
from openpilot.selfdrive.modeld.dragon_backend import npu_program
from openpilot.selfdrive.modeld import npu_models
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
  with np.load(npu_models.calibration(name)) as data:
    calibration = dict(data)
  graph = calibrate.Graph(name, MODELS_DIR / npu_models.SOURCES[name], calibration['names'])
  integer, model, wanted = calibrate.integer(name, graph, calibration), getattr(hexagon, name), []
  model.start()
  if name == 'driving':
    images, transforms = np.empty((5, 2, 6, 128, 256), np.uint8), check_npu.driving_transforms(check_npu.RPY).values()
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


# Steps of the big model: (step, part) and the name of the result. Part 1 and 2 are inside a block, with the offset of the matrix engine.
FEATURES = 150
MAX_LAYER, MAX_OUTPUT = .6, 1.       # percent. One frame after eight empty ones is an extreme input for the output networks
STAGES = [f'stages.{s}.blocks.{b}' for s, count in enumerate((3, 3, 27, 3)) for b in range(count)]
VISION = {(100, 0): 'stem', **{(100 + s, 0): f'down{s}' for s in (1, 2, 3)}, **{(i, 0): name + '.x' for i, name in enumerate(STAGES, 1)},
          **{(STAGES.index(f'stages.{s}.blocks.0') + 1, part): f'stages.{s}.blocks.0.{x}' for s in (2, 3) for part, x in ((1, 'n'), (2, 'h'))},
          (FEATURES, 1): 'features'}
POLICY = {(200 + 10 * k + i, 0): f'{side}.{i if i < 8 else "in"}' for k, side in enumerate(('off_policy', 'on_policy')) for i in (8, *range(8))}


def compare_big(hexagon, path):
  """The DSP computes the square roots of the norms in its own number format. Small differences grow from layer to layer."""
  model, largest = hexagon.driving, 0.
  with np.load(path) as data:
    reference = dict(data)
  model.views['pixels'][:] = reference['pixels']
  model.views['desire'][:], model.views['traffic_convention'][:], model.views['action_t'][:] = 0, (1, 0), (.3, .5)

  def start():                         # the model sees this frame and the one four frames before
    model.start()
    for _ in range(4):
      model.run(FEATURES, bytearray(32 * 512 * 2))
  start()
  for (step, part), name in {**VISION, **POLICY}.items():
    want = reference[name]
    sites, channels = 288 if step >= 200 else len(want), want.shape[1]
    if step >= 200:
      start()
    tensor = bytearray(sites * channels * 2)
    model.run(step, tensor, part)
    have = np.frombuffer(tensor, np.int16).reshape(sites // 32, channels // 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(sites, channels)[-len(want):]
    error = (have ^ (-32768 if part else 0)).astype(int) - want
    relative = 100 * np.linalg.norm(error) / np.linalg.norm(want.astype(float))
    largest = max(largest, relative)
    print(f'  {name}: {np.count_nonzero(error)} of {error.size} values differ, by up to {np.abs(error).max()}, {relative:.3f} %')
  start()
  model.run()
  error = 100 * np.linalg.norm(model.views['out'] - reference['outputs']) / np.linalg.norm(reference['outputs'])
  passed = largest < MAX_LAYER and error < MAX_OUTPUT
  verdict = 'passed' if passed else 'FAILED'
  print(f'big driving: {len(VISION) + len(POLICY)} steps, largest difference {largest:.3f} %, outputs {error:.3f} %: {verdict}', flush=True)
  return passed


if __name__ == '__main__':
  big = len(sys.argv) > 1
  shell, program, entry = npu_program(MODELS_DIR, big)
  files = [npu_models.npu_model(MODELS_DIR, name)[0] for name in ('big' if big else 'driving', 'monitoring')]
  dsp = Hexagon(shell.read_bytes(), program.read_bytes(), entry, *(path.read_bytes() for path in files), big)
  try:
    same = [compare('monitoring', dsp, np.random.default_rng(1)), compare_big(dsp, sys.argv[1]) if big else compare('driving', dsp, np.random.default_rng(1))]
  finally:
    dsp.close()
  sys.exit(0 if all(same) else 1)
