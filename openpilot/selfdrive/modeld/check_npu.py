#!/usr/bin/env python3
"""Compare the NPU and the GPU models with the full-precision models on recorded drives. Run it offroad on a Dragon while openpilot runs.

Run it for each new model before you publish its calibration. Without arguments it uses the newest recordings of the device.
With BIG_NPU, hexagond serves the big driving model. It has no ONNX file: --outputs saves its images and outputs, and on a PC score.py in
tinygrad's examples/openpilot/hexagon/big/convert compares them with full precision. The check then only compares driver monitoring.
--stats also measures time and power with both models at 20 Hz, and writes all results to a file. The power needs a Panda.
--export writes camera images for tinygrad's examples/openpilot/hexagon/calibrate.py instead. That works on a PC too.
--sequences writes the driving model's input of 100 consecutive frames of each drive, for quantize_policy.py.
All of them warp the images with the camera calibration of each drive, from the log of the segment, as modeld does in the car.
"""
import argparse
import dataclasses
import fcntl
import json
import multiprocessing
import os
import random
import struct
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

os.environ['SEND_RAW_PRED'] = '1'
import numpy as np

from openpilot.common.hardware import HARDWARE
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.transformations.camera import _os_config, _os_fisheye
from openpilot.common.transformations.model import DM_INPUT_SIZE, dmonitoringmodel_intrinsics, get_warp_matrix
from openpilot.selfdrive.modeld.dragon_backend import SOURCES, npu_model
from openpilot.selfdrive.modeld.fastrpc import SharedMemory
from openpilot.selfdrive.modeld.helpers import MODELS_DIR
from openpilot.selfdrive.modeld.hexagon_model import DMA_BUF_SYNC, SYNC_END, CameraSampler, HexagonModelState, HexagonMonitoringState
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

SYNC_WRITE = 2
WIDTH, HEIGHT = _os_fisheye.width, _os_fisheye.height
CAMERAS = {'driving': ('fcamera', 'ecamera'), 'monitoring': ('dcamera',)}
MONITORING_TRANSFORM = np.linalg.inv(np.dot(dmonitoringmodel_intrinsics, np.linalg.inv(_os_fisheye.intrinsics))).astype(np.float32)
RPY = np.array([0., .03, 0.], np.float32)        # a typical calibration, for a segment without a log
CONTROLS = {'desire_pulse': np.zeros(8, np.float32), 'traffic_convention': np.array([1, 0], np.float32), 'action_t': np.array([.3, .5], np.float32)}
MAX_ERROR = .5                                   # percent of all outputs
MAX_LATERAL, MAX_PROBABILITY = .05, .05          # m/s^2, and for driver monitoring
WARM_FRAMES, MEASURED_FRAMES = 160, 800


class CameraBuffer:
  """A DMA buffer, as the models get it from camerad"""
  def __init__(self):
    self.memory = SharedMemory(get_nv12_info(WIDTH, HEIGHT)[3])
    self.data, self.fd = memoryview(self.memory.map), self.memory.fd

  def write(self, frame):
    fcntl.ioctl(self.fd, DMA_BUF_SYNC, struct.pack('Q', SYNC_WRITE))
    self.data[:len(frame)] = frame.data
    fcntl.ioctl(self.fd, DMA_BUF_SYNC, struct.pack('Q', SYNC_WRITE | SYNC_END))
    return self


def frames(path, count):
  """Camera frames with the memory layout of camerad"""
  stride, y_height, uv_height, size = get_nv12_info(WIDTH, HEIGHT)
  raw = WIDTH * HEIGHT * 3 // 2
  command = ['ffmpeg', '-v', 'quiet', '-nostdin', '-i', str(path), '-vsync', '0', '-frames:v', str(count), '-pix_fmt', 'nv12', '-f', 'rawvideo', '-']
  with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
    assert process.stdout is not None
    while len(data := process.stdout.read(raw)) == raw:
      image, frame = np.frombuffer(data, np.uint8).reshape(-1, WIDTH), np.zeros(size, np.uint8)
      lines = frame[:stride * (y_height + uv_height)].reshape(-1, stride)
      lines[:HEIGHT, :WIDTH], lines[y_height:y_height + HEIGHT // 2, :WIDTH] = image[:HEIGHT], image[HEIGHT:]
      yield frame


def recordings(name, count):
  """The newest complete segment of each of the newest drives"""
  drives = {}
  for segment in sorted(Path(Paths.log_root()).glob('*--*--*'), key=lambda p: p.stat().st_mtime):
    if all((segment / f'{c}.mp4').is_file() and not list(segment.glob('*.lock')) for c in CAMERAS[name]):
      drives[segment.name.rsplit('--', 1)[0]] = segment
  return list(drives.values())[-count:]


def calibration(segment):
  """The camera calibration of a drive, as modeld gets it in the car: the last extrinsicsCalibration in the log of the segment.
  The models see the road at another angle with a wrong calibration, and the NPU conversions have their ranges from correct images."""
  from openpilot.tools.lib.logreader import LogReader
  log = next((segment / n for n in ('rlog.zst', 'rlog', 'qlog.zst', 'qlog') if (segment / n).is_file()), None)
  rpy = None
  for m in LogReader(str(log)) if log else ():
    try:
      kind = m.which()
    except Exception:          # a damaged event
      continue
    if kind == 'extrinsicsCalibration' and len(m.extrinsicsCalibration.rpyCalib) == 3:
      rpy = np.array(m.extrinsicsCalibration.rpyCalib, np.float32)
  return rpy if rpy is not None and 0 < np.abs(rpy).max() < .2 else RPY


def driving_transforms(rpy):
  cameras = (_os_config.narrow_road, _os_config.wide_road)
  return {name: get_warp_matrix(rpy, c.intrinsics, big).astype(np.float32) for name, c, big in zip(('img', 'big_img'), cameras, (False, True), strict=True)}


class FullPrecision:
  """The ONNX file in single precision, with the interfaces of the GPU models"""
  def __init__(self, name):
    from tinygrad import Tensor, TinyJit, dtypes
    from tinygrad.nn.onnx import OnnxRunner
    runner = OnnxRunner(MODELS_DIR / SOURCES[name])
    runner.graph_values = {k: v.float().realize() if isinstance(v, Tensor) and v.dtype == dtypes.float16 else v for k, v in runner.graph_values.items()}
    runner.graph_nodes = tuple(dataclasses.replace(n, opts={**n.opts, 'to': 1}) if n.op == 'Cast' and n.opts['to'] == 10 else n for n in runner.graph_nodes)
    self.inputs = {k: np.zeros(v.shape, np.uint8 if v.dtype == dtypes.uint8 else np.float32) for k, v in runner.graph_inputs.items()}
    self.jit = TinyJit(lambda **inputs: {k: v.realize() for k, v in runner(inputs).items()})
    self.tensor, self.parser = Tensor, Parser()
    self.slices = {k: slice(*v) for k, v in npu_model(MODELS_DIR, name)[1]['output_slices'].items()}
    self.samplers = [CameraSampler(WIDTH, HEIGHT) for _ in CAMERAS[name]]

  def infer(self):
    found = {k: v.numpy().copy() for k, v in self.jit(**{k: self.tensor(v).realize() for k, v in self.inputs.items()}).items()}
    for k, v in found.items():
      if k.startswith('next_'):
        self.inputs[k.removeprefix('next_')] = v
    return found['outputs'][0]

  def run_driving(self, images, transforms, controls):
    for i, (sampler, name) in enumerate(zip(self.samplers, images, strict=True)):
      sampler.run(images[name], transforms[name], self.inputs['new_img'][i])
    for name in ('traffic_convention', 'action_t'):
      self.inputs[name][:] = controls[name]
    output = self.infer()
    self.parser.parse_outputs({k: output[np.newaxis, v] for k, v in self.slices.items()})      # modeld's parser changes some outputs in place
    return {'raw_pred': output}

  def run_monitoring(self, image, calib, _):
    planes = monitoring_planes(np.frombuffer(image.data, np.uint8))
    self.inputs['input_img'][:] = planes.reshape(4, 4, *planes.shape[1:]).transpose(2, 0, 3, 1).reshape(1, -1)
    self.inputs['calib'][:] = calib
    return self.infer(), 0.


def load(name: str, backend: str) -> Callable[[list[Any], np.ndarray], np.ndarray]:
  """A function from camera images and the calibration to the raw outputs"""
  from openpilot.selfdrive.modeld import dmonitoringmodeld, modeld
  if backend == 'full':
    model = FullPrecision(name)
    run = cast(Any, model.run_driving if name == 'driving' else model.run_monitoring)
  elif name == 'driving':
    run = cast(Any, HexagonModelState(WIDTH, HEIGHT).run if backend == 'npu' else modeld.ModelState(WIDTH, HEIGHT, False).run)
  else:
    run = cast(Any, HexagonMonitoringState(WIDTH, HEIGHT).run if backend == 'npu' else dmonitoringmodeld.ModelState(WIDTH, HEIGHT).run)
  if name == 'monitoring':
    return lambda images, rpy: run(images[0], rpy, MONITORING_TRANSFORM)[0]
  transforms = {}

  def driving(images, rpy):
    if rpy.tobytes() not in transforms:      # the same tables as long as the calibration stays
      transforms.clear()
      transforms[rpy.tobytes()] = driving_transforms(rpy)
    t = transforms[rpy.tobytes()]
    return run(dict(zip(t, images, strict=True)), t, {k: v.copy() for k, v in CONTROLS.items()})['raw_pred']
  return driving


def replay(name, backend, segments, count):
  model, outputs, buffers = load(name, backend), [], [CameraBuffer() for _ in CAMERAS[name]]
  for segment in segments:
    rpy = calibration(segment)
    for recorded in zip(*(frames(segment / f'{c}.mp4', count) for c in CAMERAS[name]), strict=False):
      outputs.append(model([buffer.write(frame) for buffer, frame in zip(buffers, recorded, strict=True)], rpy).copy())
  return np.array(outputs, np.float64)


def record(segments, count, directory):
  """The images that the driving model on the NPU sees, and its outputs"""
  buffers = [CameraBuffer() for _ in CAMERAS['driving']]
  model = HexagonModelState(WIDTH, HEIGHT)
  directory.mkdir(parents=True, exist_ok=True)
  for segment in segments:
    model.model.reset()
    transforms = driving_transforms(calibration(segment))
    pixels, outputs = [], []
    for recorded in zip(*(frames(segment / f'{c}.mp4', count) for c in CAMERAS['driving']), strict=False):
      images = [buffer.write(frame) for buffer, frame in zip(buffers, recorded, strict=True)]
      model.run(dict(zip(transforms, images, strict=True)), transforms, {k: v.copy() for k, v in CONTROLS.items()})
      pixels.append(model.views['pixels'].copy())
      outputs.append(model.views['out'].copy())
    np.savez(directory / f'{segment.name}.npz', pixels=np.array(pixels), outputs=np.array(outputs))
    print(f'  {segment.name}: {len(outputs)} frames saved', flush=True)
  model.model.close()


def serves_big_model():
  model = HexagonModelState(WIDTH, HEIGHT)
  model.model.close()
  return model.big


def check(name, segments, count):
  print(f'{name}: {len(segments)} drives, {count} frames each', flush=True)
  slices, result = npu_model(MODELS_DIR, name)[1]['output_slices'], {}
  full = replay(name, 'full', segments, count)
  for backend in ('gpu', 'npu'):
    output = replay(name, backend, segments, count)
    error = 100 * np.linalg.norm(output - full) / np.linalg.norm(full)
    if name == 'driving':
      largest, limit, text = np.abs(output - full)[:, slices['action'][0]].max(), MAX_LATERAL, 'largest lateral acceleration error {:.3f} m/s^2'
    else:
      columns = [limits[0] for key, limits in slices.items() if '_prob_' in key]
      p, q = (1 / (1 + np.exp(-x[:, columns])) for x in (output, full))
      largest, limit, text = np.abs(p - q).max(), MAX_PROBABILITY, 'largest probability error {:.3f}'
    passed = len(full) > 0 and error < MAX_ERROR and largest < limit
    verdict = f' (limits {MAX_ERROR} and {limit}): {"passed" if passed else "FAILED"}' if backend == 'npu' else ''
    print(f'  {backend.upper()}: error of all outputs {error:.3f} %, {text.format(largest)}{verdict}', flush=True)
    result[backend] = {'error_percent': float(error), 'largest': float(largest)}
  return {**result, 'frames': len(full), 'passed': bool(passed)}


# ***** time and power *****

def paced(name, backend, segment, ready, begin, results):
  """One model at 20 Hz in its own process. The driver camera is 25 ms behind the road cameras."""
  images = []
  for recorded in zip(*(list(frames(segment / f'{c}.mp4', 160))[::20] for c in CAMERAS[name]), strict=True):
    images.append([CameraBuffer().write(frame) for frame in recorded])
  model, rpy = load(name, backend), calibration(segment)
  os.sched_setaffinity(0, {7})
  model(images[0], rpy)
  ready.wait()
  begin.acquire()
  start, ms, late = time.monotonic() + (0 if name == 'driving' else .025), [], 0
  for i in range(WARM_FRAMES + MEASURED_FRAMES):
    time.sleep(max(0, start + i * .05 - time.monotonic()))
    t = time.monotonic()
    model(images[i % len(images)], rpy)
    if i >= WARM_FRAMES:
      ms.append(1000 * (time.monotonic() - t))
      late += time.monotonic() > start + (i + 1) * .05
  results.put((name, float(np.mean(ms)), int(late)))


def power(seconds):
  """Mean power at the input of the internal Panda, or None without one. peripheralState has 2 Hz: it always sees the same part of a 20 Hz cycle.
  This reads the Panda directly, at random times."""
  from panda import Panda
  from panda.python.spi import PandaSpiException, PandaSpiHandle
  try:
    handle = PandaSpiHandle()
  except (PandaSpiException, OSError):
    return None
  rng, values, end = random.Random(0), [], time.monotonic() + seconds
  try:
    while time.monotonic() < end:
      health = Panda.HEALTH_STRUCT.unpack(handle.controlRead(Panda.REQUEST_IN, 0xd2, 0, 0, Panda.HEALTH_STRUCT.size))
      values.append(health[1] * health[2] / 1e6)        # mV and mA
      time.sleep(rng.uniform(.012, .036))
  finally:
    handle.close()
  return float(np.mean(values))


def measure(segments):
  """Both models together on each backend, in a symmetrical order. The idle power depends on the temperature: measure it around each run."""
  context, runs = multiprocessing.get_context('spawn'), []
  for backend in ('idle', 'gpu', 'idle', 'npu', 'idle', 'npu', 'idle', 'gpu', 'idle'):
    if backend == 'idle':
      time.sleep(20)
      runs.append({'backend': backend, 'watts': power(40)})
      print(f'  {runs[-1]}', flush=True)
      continue
    ready, begin, results = context.Barrier(len(CAMERAS) + 1), context.Semaphore(0), context.Queue()
    processes = [context.Process(target=paced, args=(name, backend, segments[name], ready, begin, results)) for name in CAMERAS]
    for process in processes:
      process.start()
    ready.wait(300)
    for _ in processes:
      begin.release()
    time.sleep(WARM_FRAMES * .05)
    watts = power(MEASURED_FRAMES * .05 - 1)
    found = [results.get(timeout=30) for _ in processes]
    for process in processes:
      process.join(30)
    runs.append({'backend': backend, 'watts': watts, 'ms': {name: ms for name, ms, _ in found}, 'late': sum(late for _, _, late in found)})
    print(f'  {runs[-1]}', flush=True)

  for i, run in enumerate(runs):
    if run['backend'] != 'idle' and run['watts'] is not None:
      run['over_idle'] = run['watts'] - (runs[i - 1]['watts'] + runs[i + 1]['watts']) / 2

  def mean(backend, value):
    values = [value(r) for r in runs if r['backend'] == backend]
    return None if None in values else float(np.mean(values))
  result = {'idle': {'watts': mean('idle', lambda r: r['watts'])}, 'late': sum(r.get('late', 0) for r in runs)}
  for backend in ('gpu', 'npu'):
    result[backend] = {'watts': mean(backend, lambda r: r['watts']), 'watts_over_idle': mean(backend, lambda r: r.get('over_idle')),
                       **{f'{name}_ms': mean(backend, lambda r, name=name: r['ms'][name]) for name in CAMERAS}}
  return result


# ***** calibration images *****

def monitoring_planes(frame):
  """The scaled image as the 16 input planes of the first layer: the pixels of each 4 x 4 block"""
  m, (width, height), stride = MONITORING_TRANSFORM, DM_INPUT_SIZE, get_nv12_info(WIDTH, HEIGHT)[0]
  columns, rows = (np.rint(m[i, i] * np.arange(size, dtype=np.float32) + m[i, 2]).astype(int) for i, size in enumerate(DM_INPUT_SIZE))
  luma = frame[:HEIGHT * stride].reshape(HEIGHT, stride)
  image = np.where((rows < HEIGHT)[:, None], luma[np.minimum(rows, HEIGHT - 1)[:, None], columns], 16).astype(np.uint8)
  return image.reshape(height // 4, 4, width // 4, 4).transpose(1, 3, 0, 2).reshape(16, height // 4, width // 4)


def export(name, segments, directory, count):
  """The input planes of the first layer: for driving, each camera four frames ago and now"""
  samplers = [CameraSampler(WIDTH, HEIGHT) for _ in range(2)]
  directory.mkdir(parents=True, exist_ok=True)
  for segment in segments:
    transforms = list(driving_transforms(calibration(segment)).values())
    wanted, history, found = {int(i) for i in np.linspace(4, 1190, count)}, [], []
    for i, images in enumerate(zip(*(frames(segment / f'{c}.mp4', 1200) for c in CAMERAS[name]), strict=False)):
      history = history[-4:] + [images]
      if i not in wanted:
        continue
      if name == 'monitoring':
        found.append(monitoring_planes(images[0]))
        continue
      planes = np.empty((2, 2, 6, 128, 256), np.uint8)
      for camera, (sampler, transform) in enumerate(zip(samplers, transforms, strict=True)):
        for k, t in enumerate((0, 4)):
          sampler.run(history[t][camera], transform, planes[camera, k])
      found.append(planes.reshape(24, 128, 256))
    if found:
      np.save(directory / f'{name}-{segment.name}.npy', np.array(found))
      print(segment.name, len(found), 'images', flush=True)


def sequences(segments, directory, count=100):
  """The input planes of consecutive frames of the driving model, as modeld makes them: (count, 2, 6, 128, 256)"""
  samplers = [CameraSampler(WIDTH, HEIGHT) for _ in range(2)]
  directory.mkdir(parents=True, exist_ok=True)
  for segment in segments:
    transforms, found = list(driving_transforms(calibration(segment)).values()), []
    for images in zip(*(frames(segment / f'{c}.mp4', count) for c in CAMERAS['driving']), strict=False):
      planes = np.empty((2, 6, 128, 256), np.uint8)
      for camera, (sampler, transform, image) in enumerate(zip(samplers, transforms, images, strict=True)):
        sampler.run(image, transform, planes[camera])
      found.append(planes)
    if len(found) == count:
      np.save(directory / f'{segment.name}.npy', np.array(found))
      print(segment.name, count, 'frames', flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('segments', nargs='*', type=Path, help='recorded segments')
  parser.add_argument('--model', choices=tuple(CAMERAS), action='append')
  parser.add_argument('--frames', type=int, default=200)
  parser.add_argument('--export', type=Path, help='directory for calibration images')
  parser.add_argument('--sequences', type=Path, help='directory for consecutive frames of the driving model, for quantize_policy.py')
  parser.add_argument('--outputs', type=Path, help='directory for the images and the outputs of the driving model on the NPU')
  parser.add_argument('--stats', type=Path, help='file for the results')
  args = parser.parse_args()
  if args.sequences is not None:
    sequences(args.segments, args.sequences)
    return
  if args.export is None and not Params().get_bool('IsOffroad'):
    parser.exit(1, 'Run this check while offroad.\n')
  segments = {}
  for name in args.model or CAMERAS:
    segments[name] = [s for s in args.segments if all((s / f'{c}.mp4').is_file() for c in CAMERAS[name])] or recordings(name, 4)
    if not segments[name]:
      parser.exit(1, f'No recordings for the {name} model.\n')
  if args.export is not None:
    for name, found in segments.items():
      export(name, found, args.export, min(args.frames, 40))
    return
  if args.stats is not None and len(segments) < len(CAMERAS):
    parser.exit(1, 'The time and power test needs both models.\n')
  HARDWARE.set_power_save(False)        # the models use CPU 7
  try:
    if 'driving' in segments and args.outputs is not None:
      record(segments['driving'], args.frames, args.outputs)
    if big := 'driving' in segments and serves_big_model():
      print('driving: hexagond serves the big model. Compare its outputs from --outputs on a PC with score.py', flush=True)
    results = {name: check(name, found, args.frames) for name, found in segments.items() if not (big and name == 'driving')}
    if args.stats is not None:
      print('time and power, both models at 20 Hz', flush=True)
      sources = {name: npu_model(MODELS_DIR, 'big' if big and name == 'driving' else name)[1]['source_sha256'] for name in CAMERAS}
      load_result = measure({name: found[0] for name, found in segments.items()})
      args.stats.write_text(json.dumps({'models': sources, 'accuracy': results, 'load': load_result}, indent=2) + '\n')
  finally:
    HARDWARE.set_power_save(True)
  parser.exit(0 if all(r['passed'] for r in results.values()) else 1)


if __name__ == '__main__':
  main()
