"""Asius v0 IMU sensor bridge backed by VamOS imud (/run/vamos/imud.sock)."""
import signal
import socket
import struct
import time

from openpilot.cereal import log
import openpilot.cereal.messaging as messaging
from openpilot.common.swaglog import cloudlog

IMUD_SOCKET = "/run/vamos/imud.sock"
OP_SUB_IMU = 0x0001

FLAG_ACCEL_VALID = 1 << 0
FLAG_GYRO_VALID = 1 << 1
FLAG_TEMP_VALID = 1 << 2

SOURCE_MAP = {
  1: log.SensorEventData.SensorSource.lsm6ds3,
  2: log.SensorEventData.SensorSource.lsm6ds3trc,
}

TEMP_INTERVAL_S = 0.5  # 2 Hz matching SERVICE_LIST['temperatureSensor']

_HDR = struct.Struct("<IHH")
_SAMPLE = struct.Struct("<Q3f3ffBB2s")
assert _SAMPLE.size == 40


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise OSError("imud closed connection")
    buf.extend(chunk)
  return bytes(buf)


def publish_imu_sample(pm: messaging.PubMaster, payload: bytes, last_temp_ns: int) -> int:
  if len(payload) < _SAMPLE.size:
    return last_temp_ns
  ts_ns, ax, ay, az, gx, gy, gz, temp_c, flags, chip_source, _ = _SAMPLE.unpack_from(payload, 0)
  source = SOURCE_MAP.get(chip_source, log.SensorEventData.SensorSource.lsm6ds3trc)

  if flags & FLAG_ACCEL_VALID:
    msg = messaging.new_message("accelerometer", valid=True)
    ev = msg.accelerometer
    ev.timestamp = ts_ns
    ev.source = source
    ev.init("acceleration").v = [ax, ay, az]
    pm.send("accelerometer", msg)

  if flags & FLAG_GYRO_VALID:
    msg = messaging.new_message("gyroscope", valid=True)
    ev = msg.gyroscope
    ev.timestamp = ts_ns
    ev.source = source
    ev.init("gyroUncalibrated").v = [gx, gy, gz]
    pm.send("gyroscope", msg)

  if (flags & FLAG_TEMP_VALID) and (ts_ns - last_temp_ns >= int(TEMP_INTERVAL_S * 1e9) or last_temp_ns == 0):
    msg = messaging.new_message("temperatureSensor", valid=True)
    ev = msg.temperatureSensor
    ev.timestamp = ts_ns
    ev.source = source
    ev.temperature = float(temp_c)
    pm.send("temperatureSensor", msg)
    last_temp_ns = ts_ns

  return last_temp_ns


def run(socket_path: str = IMUD_SOCKET) -> None:
  done = False

  def stop_handler(_signum, _frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, stop_handler)
  signal.signal(signal.SIGTERM, stop_handler)

  pm = messaging.PubMaster(["accelerometer", "gyroscope", "temperatureSensor"])
  last_temp_ns = 0

  while not done:
    sock: socket.socket | None = None
    try:
      sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      sock.settimeout(2.0)
      sock.connect(socket_path)
      sock.sendall(_HDR.pack(0, OP_SUB_IMU, 0))
      cloudlog.info(f"sensord subscribed to {socket_path}")
      while not done:
        try:
          hdr = _recv_exact(sock, _HDR.size)
        except TimeoutError:
          continue
        plen, opcode, _ = _HDR.unpack(hdr)
        if plen > 4096:
          raise OSError(f"oversized imud frame: {plen}")
        payload = _recv_exact(sock, plen) if plen > 0 else b""
        if opcode == OP_SUB_IMU:
          last_temp_ns = publish_imu_sample(pm, payload, last_temp_ns)
    except OSError:
      if not done:
        cloudlog.exception("sensord imud stream error")
        time.sleep(0.5)
    finally:
      if sock is not None:
        try:
          sock.close()
        except OSError:
          pass


def main() -> None:
  run()


if __name__ == "__main__":
  main()
