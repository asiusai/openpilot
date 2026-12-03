"""Authenticated records on the ordered Live data channel. Keys travel in the private RPC reply."""
import asyncio
import base64
import io
import json
import os
import struct
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from openpilot.system.asius.session import message_nonce

AAD = b'asius-live-v1'
CAMERAS = ('road', 'wideRoad', 'driver')
CHUNK = 16 * 1024
MAX_FRAME = 2 * 1024 * 1024


class PrivateLive:
  def __init__(self, camera, codec):
    self.camera = camera
    self.decoder = None
    if codec == "jpeg":
      import av
      self.decoder = av.CodecContext.create("h264", "r")
    self.keys = os.urandom(64)
    self.tx = AESGCM(self.keys[:32])
    self.rx = AESGCM(self.keys[32:])
    self.sent = self.received = self.frame = self.acked = self.total = 0
    self.credit = asyncio.Event()
    self.started = time.monotonic()

  def export_keys(self):
    return base64.b64encode(self.keys).decode()

  def account(self, size):
    self.total += size
    if self.total >= 1 << 30 or time.monotonic() - self.started >= 86400:
      raise ValueError('Live key expired')

  def send(self, channel, data):
    self.account(len(data))
    self.sent += 1
    channel.send(self.tx.encrypt(message_nonce(self.sent), data, AAD))

  def receive(self, data):
    if not isinstance(data, bytes) or len(data) > 4096:
      raise ValueError('Invalid Live control record')
    plaintext = self.rx.decrypt(message_nonce(self.received + 1), data, AAD)
    self.account(len(plaintext))
    self.received += 1
    return json.loads(plaintext)

  def acknowledge(self, number):
    if type(number) is int and self.acked < number <= self.frame:
      self.acked = number
      self.credit.set()

  async def stream_video(self, channel, track):
    while True:
      if self.frame - self.acked >= 6:
        # Resume at a fresh keyframe after backpressure.
        track.switch_camera(self.camera)
        track.request_keyframe()
        self.credit.clear()
        await self.credit.wait()
      frame = await track.recv()
      data = bytes(frame)
      if self.decoder is not None:
        import av
        frames = self.decoder.decode(av.Packet(data))
        if not frames:
          continue
        image = frames[-1].to_image()
        image.thumbnail((854, 480))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=75)
        data = output.getvalue()
      if not 0 < len(data) <= MAX_FRAME:
        raise ValueError('Invalid Live frame length')
      self.frame += 1
      header = struct.pack('>BIBII', 1, self.frame, CAMERAS.index(self.camera), len(data), frame.pts & 0xffffffff)
      for offset in range(0, len(data), CHUNK):
        self.send(channel, (header if offset == 0 else b'\x02') + data[offset:offset + CHUNK])
