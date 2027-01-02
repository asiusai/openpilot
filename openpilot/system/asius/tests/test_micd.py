import struct
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from openpilot.selfdrive.v0 import micd


class TestMicd(unittest.TestCase):
  def test_publish_mic_frame_emits_raw_audio_and_10hz_spl(self):
    sent = []
    pm = cast(Any, SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg))))

    spl_bytes = micd._SPL.pack(1000, 0.02, 0.015, 57.5, 0.45, 0, 1, b"\x00" * 6)
    pcm_bytes = struct.pack("<4h", -100, 0, 100, 200)
    payload = spl_bytes + pcm_bytes

    with patch("openpilot.selfdrive.v0.micd.messaging.new_message",
               side_effect=lambda *args, **kwargs: SimpleNamespace(rawAudioData=SimpleNamespace(), soundPressure=SimpleNamespace())):
      # Even frame (0): rawAudioData only
      self.assertTrue(micd.publish_mic_frame(pm, payload, 0))
      self.assertEqual([s for s, _ in sent], ["rawAudioData"])
      self.assertEqual(sent[0][1].rawAudioData.data, pcm_bytes)
      self.assertEqual(sent[0][1].rawAudioData.sampleRate, micd.SAMPLE_RATE)

      # Odd frame (1): rawAudioData + soundPressure (10 Hz)
      self.assertTrue(micd.publish_mic_frame(pm, payload, 1))
      self.assertEqual([s for s, _ in sent], ["rawAudioData", "rawAudioData", "soundPressure"])
      sp = sent[2][1].soundPressure
      self.assertAlmostEqual(sp.soundPressure, 0.02, places=6)
      self.assertAlmostEqual(sp.soundPressureWeighted, 0.015, places=6)
      self.assertAlmostEqual(sp.soundPressureWeightedDb, 57.5, places=4)

  def test_short_payload_ignored(self):
    sent = []
    pm = cast(Any, SimpleNamespace(send=lambda svc, msg: sent.append((svc, msg))))
    self.assertFalse(micd.publish_mic_frame(pm, b"\x00" * 8, 1))
    self.assertEqual(sent, [])


if __name__ == "__main__":
  unittest.main()
