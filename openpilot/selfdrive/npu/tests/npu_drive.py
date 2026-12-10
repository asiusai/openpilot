#!/usr/bin/env python3
"""Simulated drives for the NPU on a Dragon: the real hexagond, modeld and dmonitoringmodeld with 20 Hz cameras and the onroad messages.

Restart the device before this test, and stop openpilot. Each killed hexagond leaks memory until the next boot, also from an earlier test.
The test uses its own message prefix, params and log directory. --small selects the small driving model in its params. It stops, kills and restarts
every process, and turns CPUs 4-7 off while it is parked, as hardwared does. No frame may be missing, and the same driver image must always
give the same output.
"""
import argparse
import os
import random
import signal
import subprocess
import sys
import tempfile
import time

os.environ['OPENPILOT_PREFIX'] = 'npu-test'
os.environ['LOG_ROOT'] = tempfile.mkdtemp(prefix='npu-test-')
import numpy as np
from msgq.visionipc import VisionIpcServer

from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.hardware import HARDWARE
from openpilot.common.params import Params
from openpilot.selfdrive.npu.check_npu import HEIGHT, WIDTH, frames
from openpilot.selfdrive.npu.tests.npu_layers import camera_frame
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

MODULE = 'openpilot.selfdrive.npu.'
SERVICES = {'modeld': 'modelV2', 'dmonitoringmodeld': 'driverStateV2'}
STREAMS = {'fcamera': VisionStreamType.VISION_STREAM_NARROW_ROAD, 'ecamera': VisionStreamType.VISION_STREAM_WIDE_ROAD,
           'dcamera': VisionStreamType.VISION_STREAM_CABIN}
IMAGES, SKIP = 8, 40          # different images per camera, and outputs to ignore after a start


def start(name, *arguments):
  with open(f'/tmp/{name}.err', 'wb') as errors:
    return subprocess.Popen(['python3', '-m', MODULE + name, *arguments], stdout=subprocess.DEVNULL, stderr=errors,
                            env={**os.environ, 'SEND_RAW_PRED': '1'})


def start_daemon(name):
  return start(name, *(['--demo'] if name == 'modeld' else []))


def set_cpus(on):
  for i in range(4, 8):
    subprocess.run(['sudo', '-n', 'tee', f'/sys/devices/system/cpu/cpu{i}/online'], input=b'1' if on else b'0', stdout=subprocess.DEVNULL, check=True)


def camera_images(segment):
  rng, images = np.random.default_rng(2), {}
  for camera in STREAMS:
    source = [camera_frame(rng) for _ in range(IMAGES)] if segment is None else list(frames(f'{segment}/{camera}.mp4', IMAGES * 20))[::20]
    images[camera] = [x.tobytes() for x in source]
  return images


def message(service, **values):
  m = messaging.new_message(service, valid=True)
  for name, value in values.items():
    setattr(getattr(m, service), name, value)
  return m


class Drive:
  def __init__(self, images):
    stride, y_height, _, size = get_nv12_info(WIDTH, HEIGHT)
    self.images, self.server = images, VisionIpcServer('camerad')
    for stream in STREAMS.values():
      self.server.create_buffers_with_sizes(stream, 18, WIDTH, HEIGHT, size, stride, stride * y_height)
    self.server.start_listener()
    self.pm = messaging.PubMaster(['carState', 'deviceState', 'carControl', 'controlsState', 'narrowRoadCameraState', 'extrinsicsCalibration',
                                   'driverMonitoringState', 'lateralDelay'])
    self.expected: dict[int, bytes] = {}

  def send(self, n, delay, begin):
    """The messages of one 10 ms step"""
    frame, part = divmod(n, 5)
    if part == 0:
      now = time.monotonic_ns()
      for camera in ('fcamera', 'ecamera'):
        self.server.send(STREAMS[camera], self.images[camera][frame % IMAGES], frame, now, now)
      self.pm.send('narrowRoadCameraState', message('narrowRoadCameraState', frameId=frame, sensor='os04c10'))
      self.pm.send('driverMonitoringState', message('driverMonitoringState'))
    if part == delay // 10:
      time.sleep(max(0, begin + n * .01 + delay % 10 / 1000 - time.monotonic()))
      now = time.monotonic_ns()
      self.server.send(STREAMS['dcamera'], self.images['dcamera'][frame % IMAGES], frame, now, now)
    if n % 25 == 0:
      self.pm.send('extrinsicsCalibration', message('extrinsicsCalibration', rpyCalib=[0., .02, 0.]))
      self.pm.send('lateralDelay', message('lateralDelay', lateralDelay=.2))
    if n % 50 == 0:
      self.pm.send('deviceState', message('deviceState', deviceType='v0'))
    self.pm.send('carState', message('carState', vEgo=20. if n // 500 % 2 else 4.))
    for service in ('carControl', 'controlsState'):
      self.pm.send(service, message(service))

  def run(self, seconds, stop, delay, restart):
    """delay: milliseconds from the road cameras to the driver camera. restart: kill and start this daemon after 5 s. Returns the errors."""
    sockets = {s: messaging.sub_sock(s) for s in SERVICES.values()}
    processes = {name: start_daemon(name) for name in SERVICES}
    got: dict[str, list] = {s: [] for s in sockets}
    begin, n, errors = time.monotonic(), 0, []
    while (n := n + 1) < seconds * 100:
      self.send(n, delay, begin)
      for service, socket in sockets.items():
        for m in messaging.drain_sock(socket):
          x = getattr(m, service)
          got[service].append((x.frameId, 1000 * x.modelExecutionTime))
          if service == 'driverStateV2' and len(got[service]) > SKIP:
            raw = bytes(x.rawPredictions)
            if self.expected.setdefault(x.frameId % IMAGES, raw) != raw:
              errors.append(f'frame {x.frameId} has another driver output')
      if n == 500 and restart:
        processes[restart].kill()
        processes[restart].wait()
        processes[restart] = start_daemon(restart)
        got[SERVICES[restart]].clear()
      for name, process in processes.items():
        if process.poll() is not None:
          with open(f'/tmp/{name}.err') as text:
            errors.append(f'{name} stopped: {text.read()[-800:]}')
          seconds = 0
      time.sleep(max(0, begin + n * .01 - time.monotonic()))
    for process in processes.values():
      process.send_signal(stop)
    for process in processes.values():
      process.wait(20)
    report = []
    for service, values in got.items():
      ids, ms = np.array(values[SKIP:]).reshape(-1, 2).T
      missed = int(ids[-1] - ids[0] + 1 - len(ids)) if len(ids) else -1
      if missed:
        errors.append(f'{service}: {missed} frames missing')
      report.append(f'{service} {len(ids)} frames, {np.mean(ms):.1f} ms, max {np.max(ms, initial=0):.1f}')
    print(' | '.join(report), *errors, flush=True)
    return errors


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('minutes', type=float)
  parser.add_argument('--segment', help='use the images of a recorded segment')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--small', action='store_true', help='the small driving model instead of the big one')
  args = parser.parse_args()
  if subprocess.run(['pgrep', '-f', 'manager.py'], stdout=subprocess.DEVNULL).returncode == 0:
    parser.exit(1, 'Stop openpilot first.\n')
  os.makedirs('/dev/shm/msgq_npu-test', exist_ok=True)
  signal.signal(signal.SIGINT, signal.default_int_handler)       # a background job ignores it, and so would the daemons
  rng, end, drives, failed, kills = random.Random(args.seed), time.monotonic() + 60 * args.minutes, 0, 0, 0
  Params().put_bool('BigModel', not args.small)
  HARDWARE.set_power_save(False)          # as hardwared onroad: the GPU and CPU settings of a drive
  set_cpus(True)
  drive, hexagond = Drive(camera_images(args.segment)), start('hexagond')
  try:
    while time.monotonic() < end:
      drives += 1
      with open('/var/tmp/power_watchdog', 'w') as f:      # as the manager: VamOS turns the device off after one hour without it
        f.write(str(time.monotonic()))
      set_cpus(False)
      if rng.random() < .35:
        # Each SIGKILL on hexagond leaks the memory of its models until the next boot. Two are enough for one test.
        number = rng.choice([signal.SIGTERM, signal.SIGINT, *[signal.SIGKILL] * (kills < 2)])
        kills += number == signal.SIGKILL
        hexagond.send_signal(number)
      time.sleep(rng.choice([1, 2, 5, 10, 30]) if args.minutes > 5 else 1)
      if hexagond.poll() is not None:
        time.sleep(5)                # as the manager
        hexagond = start('hexagond')
      set_cpus(True)
      print(drives, end=' ', flush=True)
      failed += bool(drive.run(rng.choice([10, 12, 20]), rng.choice([signal.SIGINT, signal.SIGINT, signal.SIGKILL]), rng.choice([25, 25, 25, 0, 5, 12, 40, 47]),
                               rng.choice(['', '', *SERVICES])))
  finally:
    hexagond.send_signal(signal.SIGINT)
    hexagond.wait(30)
    HARDWARE.set_power_save(True)
    set_cpus(False)
  print(f'{drives} drives, {failed} failed')
  sys.exit(failed > 0)


if __name__ == '__main__':
  main()
