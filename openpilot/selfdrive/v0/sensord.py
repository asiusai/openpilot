"""Asius v0 sensor daemon using the Dragon GPIO controller and IMU mounting angle."""
import ctypes
import fcntl
import glob
import math
import os
import select
import signal
import struct
import threading
import time

from openpilot.cereal import log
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
I2C_SLAVE = 0x0703
I2C_RDWR = 0x0707
I2C_M_RD = 0x0001
GPIOEVENT_REQUEST_BOTH_EDGES = 0x3
GPIOHANDLE_REQUEST_INPUT = 0x1
GPIO_GET_LINEEVENT_IOCTL = 0xC030B404

LSM6DS3_REG_CTRL3_C = LSM6DS3_Accel.LSM6DS3_ACCEL_I2C_REG_CTRL3_C
LSM6DS3_IF_INC = LSM6DS3_Accel.LSM6DS3_ACCEL_IF_INC
LSM6DS3_REG_STAT = LSM6DS3_Accel.LSM6DS3_ACCEL_I2C_REG_STAT_REG
LSM6DS3_BURST_LEN = 16  # 0x1E (STAT_REG) through 0x2D (OUTZ_H_XL)
LSM6DS3_DRDY_XLDA = LSM6DS3_Accel.LSM6DS3_ACCEL_DRDY_XLDA
LSM6DS3_DRDY_GDA = LSM6DS3_Gyro.LSM6DS3_GYRO_DRDY_GDA
ACCEL_SCALE = 9.81 * 2.0 / (1 << 15)
GYRO_SCALE = (8.75 / 1000.0) * (math.pi / 180.0)
MOUNT_COS = -0.45399049973954675  # cos(117 degrees)
MOUNT_SIN = 0.8910065241883679    # sin(117 degrees)


class GPIOEventData(ctypes.Structure):
  _fields_ = [("timestamp", ctypes.c_uint64), ("id", ctypes.c_uint32)]


GPIO_EVENT_SIZE = ctypes.sizeof(GPIOEventData)


class _I2cMsg(ctypes.Structure):
  _fields_ = [
    ("addr", ctypes.c_uint16),
    ("flags", ctypes.c_uint16),
    ("len", ctypes.c_uint16),
    ("buf", ctypes.POINTER(ctypes.c_uint8)),
  ]


class _I2cRdwrIoctlData(ctypes.Structure):
  _fields_ = [
    ("msgs", ctypes.POINTER(_I2cMsg)),
    ("nmsgs", ctypes.c_uint32),
  ]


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


def rotate_v0_imu(x: float, y: float, z: float) -> list[float]:
  return [MOUNT_COS * x + MOUNT_SIN * z, y, -MOUNT_SIN * x + MOUNT_COS * z]


def last_gpio_event_timestamp(raw: bytes) -> int | None:
  count = len(raw) // GPIO_EVENT_SIZE
  if count == 0:
    return None
  offset = (count - 1) * GPIO_EVENT_SIZE
  return int(struct.unpack_from("<Q", raw, offset)[0])


def accel_event_from_raw(ts: int, source, ax_raw: int, ay_raw: int, az_raw: int) -> log.SensorEventData:
  x = ax_raw * ACCEL_SCALE
  y = ay_raw * ACCEL_SCALE
  z = az_raw * ACCEL_SCALE
  event = log.SensorEventData.new_message()
  event.timestamp = ts
  event.source = source
  event.init("acceleration").v = rotate_v0_imu(y, -x, z)
  return event


def gyro_event_from_raw(ts: int, source, gx_raw: int, gy_raw: int, gz_raw: int) -> log.SensorEventData:
  x = gx_raw * GYRO_SCALE
  y = gy_raw * GYRO_SCALE
  z = gz_raw * GYRO_SCALE
  event = log.SensorEventData.new_message()
  event.timestamp = ts
  event.source = source
  event.init("gyroUncalibrated").v = rotate_v0_imu(y, -x, z)
  return event


class LSM6DS3BurstReader:
  """Single-transaction I2C burst reader for STAT_REG (0x1E) through OUTZ_H_XL (0x2D)."""
  def __init__(self, fd: int, addr: int):
    self._fd = fd
    self._addr = addr
    self._tx = (ctypes.c_uint8 * 1)(LSM6DS3_REG_STAT)
    self._rx = (ctypes.c_uint8 * LSM6DS3_BURST_LEN)()
    self._msgs = (_I2cMsg * 2)(
      _I2cMsg(addr=addr, flags=0, len=1, buf=self._tx),
      _I2cMsg(addr=addr, flags=I2C_M_RD, len=LSM6DS3_BURST_LEN, buf=self._rx),
    )
    self._rdwr = _I2cRdwrIoctlData(msgs=self._msgs, nmsgs=2)
    fcntl.ioctl(self._fd, I2C_SLAVE, self._addr)

  def read(self) -> tuple[int, int, int, int, int, int, int]:
    fcntl.ioctl(self._fd, I2C_RDWR, self._rdwr)
    status, gx, gy, gz, ax, ay, az = struct.unpack_from("<Bxxx6h", self._rx, 0)
    return status, gx, gy, gz, ax, ay, az


class V0LSM6DS3Accel(LSM6DS3_Accel):
  def get_event(self, ts: int | None = None):
    event = super().get_event(ts)
    x, y, z = event.acceleration.v
    event.acceleration.v = rotate_v0_imu(x, y, z)
    return event


class V0LSM6DS3Gyro(LSM6DS3_Gyro):
  def get_event(self, ts: int | None = None):
    event = super().get_event(ts)
    x, y, z = event.gyroUncalibrated.v
    event.gyroUncalibrated.v = rotate_v0_imu(x, y, z)
    return event


def interrupt_loop(sensors: list[tuple[Sensor, str, bool]], stop: threading.Event) -> None:
  interrupt_sensors = [(sensor, service) for sensor, service, interrupt in sensors if interrupt]
  services = [service for _, service in interrupt_sensors]
  pm = messaging.PubMaster(services)
  fd = gpio_event_fd("sensord", 0)
  try:
    for irq in get_irqs_for_action("sensord"):
      sudo_write("2\n", f"/proc/irq/{irq}/smp_affinity_list")

    accel_entry = next(((s, svc) for s, svc in interrupt_sensors if isinstance(s, V0LSM6DS3Accel)), None)
    gyro_entry = next(((s, svc) for s, svc in interrupt_sensors if isinstance(s, V0LSM6DS3Gyro)), None)
    burst_reader: LSM6DS3BurstReader | None = None
    if accel_entry is not None and gyro_entry is not None and len(interrupt_sensors) == 2:
      accel_sensor = accel_entry[0]
      ctrl3 = accel_sensor.read(LSM6DS3_REG_CTRL3_C, 1)[0]
      if (ctrl3 & LSM6DS3_IF_INC) == 0:
        raise Sensor.SensorException(f"LSM6DS3 CTRL3_C IF_INC not enabled: 0x{ctrl3:02x}")
      burst_reader = LSM6DS3BurstReader(accel_sensor.bus._fd, accel_sensor.device_address)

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
      raw = os.read(fd, GPIO_EVENT_SIZE * 16)
      ts = last_gpio_event_timestamp(raw)
      if ts is None:
        continue
      # The Dragon GPIO timestamp is CLOCK_MONOTONIC, the messaging clock.
      if burst_reader is not None and accel_entry is not None and gyro_entry is not None:
        status, gx, gy, gz, ax, ay, az = burst_reader.read()
        accel_sensor, accel_service = accel_entry
        if (status & LSM6DS3_DRDY_XLDA) and accel_sensor.is_data_valid():
          msg = messaging.new_message(accel_service, valid=True)
          setattr(msg, accel_service, accel_event_from_raw(ts, accel_sensor.source, ax, ay, az))
          pm.send(accel_service, msg)
        gyro_sensor, gyro_service = gyro_entry
        if (status & LSM6DS3_DRDY_GDA) and gyro_sensor.is_data_valid():
          msg = messaging.new_message(gyro_service, valid=True)
          setattr(msg, gyro_service, gyro_event_from_raw(ts, gyro_sensor.source, gx, gy, gz))
          pm.send(gyro_service, msg)
      else:
        for sensor, service in interrupt_sensors:
          try:
            event = sensor.get_event(ts)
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
