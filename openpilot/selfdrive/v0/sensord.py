"""Asius v0 sensor daemon using the Dragon GPIO controller and IMU mounting angle."""
import ctypes
import fcntl
import glob
import os
import select
import signal
import threading
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.realtime import Ratekeeper, config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import sudo_write
from openpilot.system.sensord.sensors.i2c_sensor import Sensor
from openpilot.system.sensord.sensors.lsm6ds3_accel import LSM6DS3_Accel
from openpilot.system.sensord.sensors.lsm6ds3_gyro import LSM6DS3_Gyro
from openpilot.system.sensord.sensors.lsm6ds3_temp import LSM6DS3_Temp

TLMM = "/sys/bus/platform/devices/f100000.pinctrl"
I2C_BUS_IMU = 1
GPIOEVENT_REQUEST_BOTH_EDGES = 0x3
GPIOHANDLE_REQUEST_INPUT = 0x1
GPIO_GET_LINEEVENT_IOCTL = 0xC030B404


class GPIOEventData(ctypes.Structure):
  _fields_ = [("timestamp", ctypes.c_uint64), ("id", ctypes.c_uint32)]


class GPIOEventRequest(ctypes.Structure):
  _fields_ = [
    ("lineoffset", ctypes.c_uint32),
    ("handleflags", ctypes.c_uint32),
    ("eventflags", ctypes.c_uint32),
    ("label", ctypes.c_char * 32),
    ("fd", ctypes.c_int),
  ]


def gpio_event_fd(label: str, pin: int) -> int:
  chips = glob.glob(f"{TLMM}/gpiochip*")
  if not chips:
    raise FileNotFoundError(f"TLMM gpiochip not found under {TLMM}")
  request = GPIOEventRequest()
  request.lineoffset = pin
  request.handleflags = GPIOHANDLE_REQUEST_INPUT
  request.eventflags = GPIOEVENT_REQUEST_BOTH_EDGES
  request.label = label.encode("utf-8")[:31] + b"\0"
  chip = os.path.basename(chips[0])
  chip_fd = os.open(f"/dev/{chip}", os.O_RDONLY)
  try:
    fcntl.ioctl(chip_fd, GPIO_GET_LINEEVENT_IOCTL, request)
  finally:
    os.close(chip_fd)
  return int(request.fd)


class V0LSM6DS3Accel(LSM6DS3_Accel):
  def get_event(self, ts: int | None = None):
    event = super().get_event(ts)
    x, y, z = event.acceleration.v
    c, s = -0.45399049973954675, 0.8910065241883679  # cos/sin(117 degrees)
    event.acceleration.v = [c * x + s * z, y, -s * x + c * z]
    return event


class V0LSM6DS3Gyro(LSM6DS3_Gyro):
  def get_event(self, ts: int | None = None):
    event = super().get_event(ts)
    x, y, z = event.gyroUncalibrated.v
    c, s = -0.45399049973954675, 0.8910065241883679  # cos/sin(117 degrees)
    event.gyroUncalibrated.v = [c * x + s * z, y, -s * x + c * z]
    return event


def interrupt_loop(sensors: list[tuple[Sensor, str, bool]], stop: threading.Event) -> None:
  services = [service for _, service, interrupt in sensors if interrupt]
  pm = messaging.PubMaster(services)
  fd = gpio_event_fd("sensord", 0)
  try:
    for irq in get_irqs_for_action("sensord"):
      sudo_write("2\n", f"/proc/irq/{irq}/smp_affinity_list")

    poller = select.poll()
    poller.register(fd, select.POLLIN | select.POLLPRI)
    while not stop.is_set():
      events = poller.poll(100)
      if not events:
        cloudlog.error("poll timed out")
        continue
      if not (events[0][1] & (select.POLLIN | select.POLLPRI)):
        cloudlog.error("no poll events set")
        continue
      raw = os.read(fd, ctypes.sizeof(GPIOEventData) * 16)
      if len(raw) < ctypes.sizeof(GPIOEventData):
        continue
      event_data = GPIOEventData.from_buffer_copy(raw)
      # The Dragon GPIO timestamp is CLOCK_MONOTONIC, the messaging clock.
      for sensor, service, interrupt in sensors:
        if not interrupt:
          continue
        try:
          event = sensor.get_event(event_data.timestamp)
          if sensor.is_data_valid():
            msg = messaging.new_message(service, valid=True)
            setattr(msg, service, event)
            pm.send(service, msg)
        except Sensor.DataNotReady:
          pass
  finally:
    os.close(fd)


def get_irqs_for_action(action: str) -> list[str]:
  from openpilot.common.gpio import get_irqs_for_action as get_irqs
  return get_irqs(action)


def polling_loop(sensor: Sensor, service: str, stop: threading.Event) -> None:
  pm = messaging.PubMaster([service])
  rk = Ratekeeper(SERVICE_LIST[service].frequency, print_delay_threshold=None)
  while not stop.is_set():
    try:
      event = sensor.get_event()
      if sensor.is_data_valid():
        msg = messaging.new_message(service, valid=True)
        setattr(msg, service, event)
        pm.send(service, msg)
    except Sensor.DataNotReady:
      pass
    rk.keep_time()


def _run_sensor_thread(target, args, stop: threading.Event, errors: list[BaseException]) -> None:
  try:
    target(*args)
  except BaseException as error:
    errors.append(error)
    cloudlog.exception("sensord.thread_failed")
    stop.set()


def main() -> None:
  config_realtime_process([2], 10)
  sensors: list[tuple[Sensor, str, bool]] = [
    (V0LSM6DS3Accel(I2C_BUS_IMU), "accelerometer", True),
    (V0LSM6DS3Gyro(I2C_BUS_IMU), "gyroscope", True),
    (LSM6DS3_Temp(I2C_BUS_IMU), "temperatureSensor", False),
  ]
  for sensor, _, _ in sensors:
    try:
      sensor.reset()
    except Exception:
      cloudlog.exception(f"Error initializing {sensor} sensor")

  stop = threading.Event()
  errors: list[BaseException] = []
  threads = [threading.Thread(target=_run_sensor_thread, args=(interrupt_loop, (sensors, stop), stop, errors),
                              daemon=True, name="sensord-interrupt")]
  for sensor, service, interrupt in sensors:
    try:
      sensor.init()
      if not interrupt:
        threads.append(threading.Thread(target=_run_sensor_thread,
                                        args=(polling_loop, (sensor, service, stop), stop, errors),
                                        daemon=True, name=f"sensord-{service}"))
    except Exception:
      cloudlog.exception(f"Error initializing {service} sensor")

  old_sigint = signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
  old_sigterm = signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
  try:
    for thread in threads:
      thread.start()
    while any(thread.is_alive() for thread in threads):
      time.sleep(1)
  except KeyboardInterrupt:
    stop.set()
  finally:
    stop.set()
    for thread in threads:
      if thread.is_alive():
        thread.join()
    for sensor, _, _ in sensors:
      try:
        sensor.shutdown()
      except Exception:
        cloudlog.exception("Error shutting down sensor")
    signal.signal(signal.SIGINT, old_sigint)
    signal.signal(signal.SIGTERM, old_sigterm)
  if errors:
    raise RuntimeError("sensord sensor thread failed") from errors[0]


if __name__ == "__main__":
  main()
