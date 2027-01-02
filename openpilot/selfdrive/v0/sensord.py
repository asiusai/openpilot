"""Asius v0 IMU sensor daemon backed by the mainline Linux st_lsm6dsx IIO driver."""
import os
from pathlib import Path
import select
import signal
import struct
import time

from openpilot.cereal import log
import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog

IIO_SYSFS = Path("/sys/bus/iio/devices")
ODR_HZ = "104"
TEMP_INTERVAL_S = 0.5  # 2 Hz matching SERVICE_LIST['temperatureSensor']

# st_lsm6dsx IIO buffered scan: int16 x, y, z + 2-byte pad + int64 timestamp_ns
_IIO_SAMPLE = struct.Struct("<hhh2xq")
assert _IIO_SAMPLE.size == 16

DEFAULT_MOUNT_MATRIX = (
  (0.0, -0.4539905, 0.8910065),
  (-1.0, 0.0, 0.0),
  (0.0, -0.8910065, -0.4539905),
)


def parse_mount_matrix(text: str) -> tuple[tuple[float, float, float], ...]:
  rows = []
  for row in text.strip().split(";"):
    vals = [float(v.strip()) for v in row.split(",") if v.strip()]
    if len(vals) == 3:
      rows.append((vals[0], vals[1], vals[2]))
  if len(rows) == 3:
    return tuple(rows)
  return DEFAULT_MOUNT_MATRIX


def apply_matrix(m: tuple[tuple[float, float, float], ...], x: float, y: float, z: float) -> list[float]:
  return [
    m[0][0] * x + m[0][1] * y + m[0][2] * z,
    m[1][0] * x + m[1][1] * y + m[1][2] * z,
    m[2][0] * x + m[2][1] * y + m[2][2] * z,
  ]


def _write_sys(path: Path, value: str) -> None:
  path.write_text(value)


def _read_float(path: Path, default: float) -> float:
  try:
    return float(path.read_text().strip())
  except (OSError, ValueError):
    return default


def find_lsm6dsx_devices(sysfs_root: Path = IIO_SYSFS) -> tuple[Path | None, Path | None, int]:
  accel_dir = None
  gyro_dir = None
  source = log.SensorEventData.SensorSource.lsm6ds3trc
  if not sysfs_root.is_dir():
    return None, None, source
  for entry in sorted(sysfs_root.iterdir()):
    name_path = entry / "name"
    if not name_path.is_file():
      continue
    name = name_path.read_text().strip()
    if name.startswith("lsm6ds") and name.endswith("_accel"):
      accel_dir = entry
      if name == "lsm6ds3_accel":
        source = log.SensorEventData.SensorSource.lsm6ds3
    elif name.startswith("lsm6ds") and name.endswith("_gyro"):
      gyro_dir = entry
  return accel_dir, gyro_dir, source


def configure_iio_buffer(dev_dir: Path, chan_prefix: str) -> tuple[int, float, tuple[tuple[float, float, float], ...]]:
  _write_sys(dev_dir / "buffer" / "enable", "0")
  clk_path = dev_dir / "current_timestamp_clock"
  if clk_path.exists():
    _write_sys(clk_path, "monotonic")
  _write_sys(dev_dir / "sampling_frequency", ODR_HZ)
  wm_path = dev_dir / "buffer" / "watermark"
  if wm_path.exists():
    _write_sys(wm_path, "1")
  hw_wm_path = dev_dir / "hwfifo_watermark"
  if hw_wm_path.exists():
    _write_sys(hw_wm_path, "1")

  scan_dir = dev_dir / "scan_elements"
  for axis in ("x", "y", "z"):
    _write_sys(scan_dir / f"{chan_prefix}_{axis}_en", "1")
  _write_sys(scan_dir / "in_timestamp_en", "1")

  scale = _read_float(dev_dir / f"{chan_prefix}_scale", 0.000598550 if "accel" in chan_prefix else 0.000152716)
  matrix = DEFAULT_MOUNT_MATRIX
  for mp in (dev_dir / f"{chan_prefix}_mount_matrix", dev_dir / "mount_matrix"):
    if mp.is_file():
      try:
        matrix = parse_mount_matrix(mp.read_text())
        break
      except (OSError, ValueError):
        pass

  _write_sys(dev_dir / "buffer" / "enable", "1")
  fd = os.open(f"/dev/{dev_dir.name}", os.O_RDONLY | os.O_NONBLOCK)
  return fd, scale, matrix


def disable_iio_buffer(dev_dir: Path | None) -> None:
  if dev_dir is None:
    return
  try:
    _write_sys(dev_dir / "buffer" / "enable", "0")
  except OSError:
    pass


def run(sysfs_root: Path = IIO_SYSFS) -> None:
  done = False

  def stop_handler(_signum, _frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, stop_handler)
  signal.signal(signal.SIGTERM, stop_handler)

  try:
    config_realtime_process(2, 10)
  except Exception:
    pass

  pm = messaging.PubMaster(["accelerometer", "gyroscope", "temperatureSensor"])

  while not done:
    accel_dir, gyro_dir, source = find_lsm6dsx_devices(sysfs_root)
    if accel_dir is None or gyro_dir is None:
      time.sleep(0.5)
      continue

    accel_fd = -1
    gyro_fd = -1
    temp_fd = -1
    try:
      accel_fd, accel_scale, accel_mat = configure_iio_buffer(accel_dir, "in_accel")
      gyro_fd, gyro_scale, gyro_mat = configure_iio_buffer(gyro_dir, "in_anglvel")

      temp_raw_path = accel_dir / "in_temp_raw"
      temp_scale = _read_float(accel_dir / "in_temp_scale", 1000.0 / 256.0)
      temp_offset = _read_float(accel_dir / "in_temp_offset", 25.0 * 256.0)
      if temp_raw_path.is_file():
        temp_fd = os.open(str(temp_raw_path), os.O_RDONLY)

      cloudlog.info(f"sensord streaming st_lsm6dsx IIO ({accel_dir.name}, {gyro_dir.name})")
      accel_buf = bytearray()
      gyro_buf = bytearray()
      last_temp_s = 0.0

      while not done:
        ready, _, _ = select.select([accel_fd, gyro_fd], [], [], 0.25)
        for fd in ready:
          try:
            chunk = os.read(fd, _IIO_SAMPLE.size * 32)
          except BlockingIOError:
            continue
          if not chunk:
            continue
          if fd == accel_fd:
            accel_buf.extend(chunk)
            count = len(accel_buf) // _IIO_SAMPLE.size
            for i in range(count):
              rx, ry, rz, ts_ns = _IIO_SAMPLE.unpack_from(accel_buf, i * _IIO_SAMPLE.size)
              v = apply_matrix(accel_mat, rx * accel_scale, ry * accel_scale, rz * accel_scale)
              msg = messaging.new_message("accelerometer", valid=True)
              ev = msg.accelerometer
              ev.timestamp = ts_ns
              ev.source = source
              ev.init("acceleration").v = v
              pm.send("accelerometer", msg)
            if count:
              del accel_buf[:count * _IIO_SAMPLE.size]
          else:
            gyro_buf.extend(chunk)
            count = len(gyro_buf) // _IIO_SAMPLE.size
            for i in range(count):
              rx, ry, rz, ts_ns = _IIO_SAMPLE.unpack_from(gyro_buf, i * _IIO_SAMPLE.size)
              v = apply_matrix(gyro_mat, rx * gyro_scale, ry * gyro_scale, rz * gyro_scale)
              msg = messaging.new_message("gyroscope", valid=True)
              ev = msg.gyroscope
              ev.timestamp = ts_ns
              ev.source = source
              ev.init("gyroUncalibrated").v = v
              pm.send("gyroscope", msg)
            if count:
              del gyro_buf[:count * _IIO_SAMPLE.size]

        now_s = time.monotonic()
        if temp_fd >= 0 and (now_s - last_temp_s >= TEMP_INTERVAL_S or last_temp_s == 0.0):
          try:
            raw_t = int(os.pread(temp_fd, 32, 0).decode().strip())
            temp_c = (raw_t + temp_offset) * temp_scale / 1000.0
            msg = messaging.new_message("temperatureSensor", valid=True)
            ev = msg.temperatureSensor
            ev.timestamp = time.monotonic_ns()
            ev.source = source
            ev.temperature = float(temp_c)
            pm.send("temperatureSensor", msg)
            last_temp_s = now_s
          except (OSError, ValueError):
            pass
    except OSError:
      if not done:
        cloudlog.exception("sensord IIO stream error")
        time.sleep(0.5)
    finally:
      for fd in (accel_fd, gyro_fd, temp_fd):
        if fd >= 0:
          try:
            os.close(fd)
          except OSError:
            pass
      disable_iio_buffer(accel_dir)
      disable_iio_buffer(gyro_dir)


def main() -> None:
  run()


if __name__ == "__main__":
  main()
