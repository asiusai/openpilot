import unittest
from typing import cast
import socket

from openpilot.selfdrive.v0.ledd import AGENT_MAX_LINE_BYTES, AgentLeds


class _ReceiveSocket:
  def __init__(self, chunks):
    self.chunks = iter(chunks)
    self.closed = False

  def recv(self, _size):
    try:
      return next(self.chunks)
    except StopIteration:
      raise BlockingIOError from None

  def close(self):
    self.closed = True


class _TimeoutSocket:
  def __init__(self):
    self.timeout = None
    self.closed = False

  def settimeout(self, timeout):
    self.timeout = timeout

  def sendall(self, _data):
    raise TimeoutError("peer stopped reading")

  def close(self):
    self.closed = True


class TestAgentLedsReliability(unittest.TestCase):
  def test_button_parser_ignores_non_object_json(self):
    leds = AgentLeds()
    sock = _ReceiveSocket([b'[]\n{"type":"button","action":"press"}\n'])
    leds.sock = cast(socket.socket, sock)

    self.assertTrue(leds.button_pressed(0))
    self.assertIs(leds.sock, sock)

  def test_oversized_unterminated_input_closes_client(self):
    leds = AgentLeds()
    payload = b"x" * (AGENT_MAX_LINE_BYTES + 1)
    sock = _ReceiveSocket([payload[:4096], payload[4096:8192], payload[8192:12288], payload[12288:]])
    leds.sock = cast(socket.socket, sock)

    self.assertFalse(leds.button_pressed(0))
    self.assertTrue(sock.closed)
    self.assertIsNone(leds.sock)

  def test_send_timeout_closes_client_socket(self):
    leds = AgentLeds()
    sock = _TimeoutSocket()
    leds.sock = cast(socket.socket, sock)

    leds._send({"type": "leds"})

    self.assertEqual(sock.timeout, 1.0)
    self.assertTrue(sock.closed)
    self.assertIsNone(leds.sock)
