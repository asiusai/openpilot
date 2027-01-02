import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from openpilot.common.hardware.asius import vamos_ipc
from openpilot.system.ubloxd import m10d


def _ubx_packet(cls: int, mid: int, payload: bytes) -> bytes:
  body = bytes((cls, mid)) + struct.pack("<H", len(payload)) + payload
  a = b = 0
  for byte in body:
    a = (a + byte) & 0xFF
    b = (b + a) & 0xFF
  return b"\xb5\x62" + body + bytes((a, b))


class TestM10dGnssdBridge(unittest.TestCase):
  def test_stream_gnssd_publishes_raw_and_pvt_and_invalidates_on_eof(self):
    # Minimal valid 92-byte UBX-NAV-PVT payload with 3D fix + confirmed UTC
    pvt = bytearray(92)
    struct.pack_into("<I", pvt, 0, 123456)  # iTOW
    struct.pack_into("<HBBBBB", pvt, 4, 2027, 1, 1, 12, 0, 0)
    pvt[11] = 0x07  # valid: date + time + fullyResolved
    pvt[20] = 3     # fixType: 3D
    pvt[21] = 0x01  # flags: gnssFixOK
    pvt[22] = 0xC0  # flags2: confirmedAvai + confirmedDate + confirmedTime
    struct.pack_into("<ii", pvt, 24, 247535740, 594369620)  # lon, lat (1e-7 deg)
    ubx_frame = _ubx_packet(0x01, 0x07, bytes(pvt))

    sent = []
    pm = SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg)))

    with tempfile.TemporaryDirectory() as tmp:
      sock_path = str(Path(tmp) / "gnssd.sock")
      srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      srv.bind(sock_path)
      srv.listen(1)

      def serve():
        conn, _ = srv.accept()
        with conn:
          op, _, _ = vamos_ipc.read_frame(conn)
          assert op == m10d.OP_SUB_GNSS
          conn.sendall(vamos_ipc.HDR.pack(len(ubx_frame), m10d.OP_RAW_UBX, 0) + ubx_frame)

      t = threading.Thread(target=serve, daemon=True)
      t.start()
      client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      client.connect(sock_path)
      try:
        with self.assertRaises(OSError):
          m10d.stream_gnssd(client, pm)
      finally:
        client.close()
        srv.close()
        t.join(timeout=1.0)

    services = [svc for svc, _ in sent]
    self.assertEqual(services, ["ubloxRaw", "gpsLocationExternal", "gpsLocationExternal"])
    self.assertEqual(sent[0][1].ubloxRaw, ubx_frame)
    self.assertTrue(sent[1][1].valid)
    self.assertTrue(sent[1][1].gpsLocationExternal.hasFix)
    self.assertFalse(sent[2][1].valid)

  def test_stream_gnssd_raises_on_stale_timeout(self):
    sent = []
    pm = SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg)))
    fake_sock = mock.MagicMock()
    fake_sock.recv.side_effect = TimeoutError()
    with mock.patch.object(m10d.time, "monotonic", side_effect=[10.0, 12.0, 12.0]):
      with self.assertRaisesRegex(TimeoutError, "stalled"):
        m10d.stream_gnssd(fake_sock, pm)
    self.assertEqual(len(sent), 1)
    self.assertFalse(sent[0][1].valid)


if __name__ == "__main__":
  unittest.main()
