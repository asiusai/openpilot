"""Asius v0 microphone bridge backed by VamOS audiod (/run/vamos/audiod.sock)."""
import signal
import socket
import struct
import time

from openpilot.cereal import messaging
from openpilot.common.swaglog import cloudlog

AUDIOD_SOCKET = "/run/vamos/audiod.sock"
OP_SUB_MIC = 0x0005
SAMPLE_RATE = 48000

_HDR = struct.Struct("<IHH")
_SPL = struct.Struct("<QffffBB6s")
assert _SPL.size == 32


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise OSError("audiod closed mic stream")
    buf.extend(chunk)
  return bytes(buf)


def publish_mic_frame(pm: messaging.PubMaster, payload: bytes, frame_index: int) -> bool:
  if len(payload) < _SPL.size:
    return False
  _, unw, weighted, weighted_db, _, _, _, _ = _SPL.unpack_from(payload, 0)
  pcm = payload[_SPL.size:]
  if pcm:
    raw_msg = messaging.new_message("rawAudioData", valid=True)
    raw_msg.rawAudioData.data = pcm
    raw_msg.rawAudioData.sampleRate = SAMPLE_RATE
    pm.send("rawAudioData", raw_msg)
  # audiod pushes 50 ms periods (20 Hz); publish soundPressure at 10 Hz to match SERVICE_LIST.
  if frame_index % 2 == 1:
    sp_msg = messaging.new_message("soundPressure", valid=True)
    sp_msg.soundPressure.soundPressure = float(unw)
    sp_msg.soundPressure.soundPressureWeighted = float(weighted)
    sp_msg.soundPressure.soundPressureWeightedDb = float(weighted_db)
    pm.send("soundPressure", sp_msg)
  return True


def run(socket_path: str = AUDIOD_SOCKET) -> None:
  done = False

  def stop_handler(_signum, _frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, stop_handler)
  signal.signal(signal.SIGTERM, stop_handler)

  pm = messaging.PubMaster(["soundPressure", "rawAudioData"])
  while not done:
    sock: socket.socket | None = None
    try:
      sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      sock.settimeout(2.0)
      sock.connect(socket_path)
      sock.sendall(_HDR.pack(0, OP_SUB_MIC, 0))
      cloudlog.info(f"micd subscribed to {socket_path}")
      frame_idx = 0
      while not done:
        try:
          hdr = _recv_exact(sock, _HDR.size)
        except TimeoutError:
          continue
        plen, opcode, _ = _HDR.unpack(hdr)
        if plen > 256 * 1024:
          raise OSError(f"oversized audiod mic frame: {plen}")
        payload = _recv_exact(sock, plen) if plen > 0 else b""
        if opcode == OP_SUB_MIC and publish_mic_frame(pm, payload, frame_idx):
          frame_idx += 1
    except OSError:
      if not done:
        cloudlog.exception("micd audiod stream error")
        time.sleep(1.0)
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
