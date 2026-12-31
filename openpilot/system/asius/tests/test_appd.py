import json
import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from unittest.mock import patch

from openpilot.system.asius import appd


class FakeSocket:
  def __init__(self, incoming: bytes):
    self.incoming = incoming
    self.sent: list[bytes] = []
    self.closed = False

  def recv(self, _size: int) -> bytes:
    data, self.incoming = self.incoming, b""
    return data

  def sendall(self, data: bytes) -> None:
    self.sent.append(data)

  def close(self) -> None:
    self.closed = True


class TestAppd(unittest.TestCase):
  def test_saturated_rpc_pool_returns_busy_without_submission(self):
    sock = FakeSocket(b'{"type":"call","id":9,"method":"getParams"}\n')
    connection = appd.AgentConnection(cast(socket.socket, sock))
    with patch.object(appd, "_in_flight_calls", appd.threading.BoundedSemaphore(0)):
      with ThreadPoolExecutor(max_workers=1) as pool:
        appd.serve_calls(connection, pool)
      response = json.loads(sock.sent[0])

    self.assertEqual(response["id"], 9)
    self.assertEqual(response["error"]["code"], appd.RPC_BUSY)
    self.assertRegex(response["error"]["message"].lower(), "busy")


if __name__ == "__main__":
  unittest.main()
