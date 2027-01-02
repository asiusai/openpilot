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
_IIO_SAMPLE = struct.Struct("<hhh2xq")  # int16 x, y, z + 2B pad + int64 timestamp_ns
DEFAULT_MOUNT_MATRIX = ((0.0, -0.4539905, 0.8910065), (-1.0, 0.0, 0.0), (0.0, -0.8910065, -0.4539905))


def parse_mount_matrix(text: str) -> tuple[tuple[float, float, float], ...]:
  rows = [tuple(float(v) for v in row.split(",") if v.strip()) for row in text.strip().split(";")]
  if len(rows) == 3 and all(len(r) == 3 for r in rows):
    return ((rows[0][0], rows[0][1], rows[0][2]), (rows[1][0], rows[1][1], rows[1][2]), (rows[2][0], rows[2][1], rows[2][2]))
  return DEFAULT_MOUNT_MATRIX


def apply_matrix(m: tuple[tuple[float, float, float], ...], x: float, y: float, z: float) -> list[float]:
  return [r[0] * x + r[1] * y + r[2] * z for r in m]


def _read_float(path: Path, default: float) -> float:
  try:
    return float(path.read_text().strip())
  except (OSError, ValueError):
    return default


def find_lsm6dsx_devices(sysfs_root: Path = IIO_SYSFS) -> tuple[Path | None, Path | None, int]:
  accel_dir = gyro_dir = None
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
  (dev_dir / "buffer" / "enable").write_text("0")
  for rel, val in (("current_timestamp_clock", "monotonic"), ("buffer/watermark", "1"), ("hwfifo_watermark", "1")):
    if (p := dev_dir / rel).exists():
      p.write_text(val)
  (dev_dir / "sampling_frequency").write_text(ODR_HZ)
  for axis in ("x", "y", "z"):
    (dev_dir / "scan_elements" / f"{chan_prefix}_{axis}_en").write_text("1")
  (dev_dir / "scan_elements" / "in_timestamp_en").write_text("1")

  scale = _read_float(dev_dir / f"{chan_prefix}_scale", 0.000598550 if "accel" in chan_prefix else 0.000152716)
  matrix = DEFAULT_MOUNT_MATRIX
  for mp in (dev_dir / f"{chan_prefix}_mount_matrix", dev_dir / "mount_matrix"):
    if mp.is_file():
      try:
        matrix = parse_mount_matrix(mp.read_text())
        break
      except (OSError, ValueError):
        pass

  (dev_dir / "buffer" / "enable").write_text("1")
  return os.open(f"/dev/{dev_dir.name}", os.O_RDONLY | os.O_NONBLOCK), scale, matrix


def disable_iio_buffer(dev_dir: Path | None) -> None:
  if dev_dir is not None:
    try:
      (dev_dir / "buffer" / "enable").write_text("0")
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

    accel_fd = gyro_fd = temp_fd = -1
    try:
      accel_fd, accel_scale, accel_mat = configure_iio_buffer(accel_dir, "in_accel")
      gyro_fd, gyro_scale, gyro_mat = configure_iio_buffer(gyro_dir, "in_anglvel")
      streams = {
        accel_fd: (bytearray(), accel_scale, accel_mat, "accelerometer", "acceleration"),
        gyro_fd: (bytearray(), gyro_scale, gyro_mat, "gyroscope", "gyroUncalibrated"),
      }
      temp_raw = accel_dir / "in_temp_raw"
      temp_scale = _read_float(accel_dir / "in_temp_scale", 1000.0 / 256.0)
      temp_offset = _read_float(accel_dir / "in_temp_offset", 25.0 * 256.0)
      if temp_raw.is_file():
        temp_fd = os.open(str(temp_raw), os.O_RDONLY)

      cloudlog.info(f"sensord streaming st_lsm6dsx IIO ({accel_dir.name}, {gyro_dir.name})")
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
          buf, scale, mat, service, field = streams[fd]
          buf.extend(chunk)
          count = len(buf) // _IIO_SAMPLE.size
          for i in range(count):
            rx, ry, rz, ts_ns = _IIO_SAMPLE.unpack_from(buf, i * _IIO_SAMPLE.size)
            msg = messaging.new_message(service, valid=True)
            ev = getattr(msg, service)
            ev.timestamp = ts_ns
            ev.source = source
            ev.init(field).v = apply_matrix(mat, rx * scale, ry * scale, rz * scale)
            pm.send(service, msg)
          if count:
            del buf[:count * _IIO_SAMPLE.size]

        now_s = time.monotonic()
        if temp_fd >= 0 and (now_s - last_temp_s >= TEMP_INTERVAL_S or last_temp_s == 0.0):
          try:
            raw_t = int(os.pread(temp_fd, 32, 0).decode().strip())
            msg = messaging.new_message("temperatureSensor", valid=True)
            msg.temperatureSensor.timestamp = time.monotonic_ns()
            msg.temperatureSensor.source = source
            msg.temperatureSensor.temperature = float((raw_t + temp_offset) * temp_scale / 1000.0)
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
