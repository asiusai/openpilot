import json
import math
import os
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui import pairing_speech
from openpilot.selfdrive.v0.soundd import (
  AMBIENT_DB,
  DB_SCALE,
  MAX_VOLUME,
  MIN_VOLUME,
  OFFROAD_SPEECH_VOLUME,
  SOUND_FEEDBACK_HOLD_TIME,
  VOLUME_BASE,
  Soundd,
)
from openpilot.selfdrive.v0.sound_shaping import shape_v0_sound, shape_v0_speech
from openpilot.system.asius.vamos import CONFIRM_SECONDS, read_confirmation

AudibleAlert = log.SelfdriveState.AudibleAlert


class TestSounddV0(OpenpilotTestCase):
  def test_calculate_volume_tracks_mic_loudness(self):
    s = Soundd()
    self.assertAlmostEqual(s.calculate_volume(AMBIENT_DB), math.pow(VOLUME_BASE, MIN_VOLUME - 1), places=6)
    self.assertAlmostEqual(s.calculate_volume(AMBIENT_DB + DB_SCALE), MAX_VOLUME, places=6)
    mid = s.calculate_volume(AMBIENT_DB + DB_SCALE / 2)
    self.assertGreater(mid, s.calculate_volume(AMBIENT_DB))
    self.assertLess(mid, MAX_VOLUME)

  def test_offroad_speech_volume(self):
    s = Soundd()
    s.current_volume = 0.2
    s.pairing_speech.clip = np.ones(64, dtype=np.float32)

    s.offroad_speech = False
    onroad_out = s.get_sound_data(32)
    self.assertAlmostEqual(float(np.max(np.abs(onroad_out))), 0.2, places=6)

    s.offroad_speech = True
    offroad_out = s.get_sound_data(32)
    self.assertAlmostEqual(float(np.max(np.abs(offroad_out))), OFFROAD_SPEECH_VOLUME, places=6)

  def test_shape_v0_sound_attenuates_sub_resonance_and_preserves_siren(self):
    t = np.arange(4800, dtype=np.float32) / 48000.0
    low = 0.25 * np.sin(2.0 * np.pi * 400.0 * t)
    low_rms = float(np.sqrt(np.mean(shape_v0_sound(low) ** 2)))
    self.assertLess(low_rms, 0.14)

    chime = (0.15 * np.sin(2.0 * np.pi * 500.0 * t) + 0.20 * np.sin(2.0 * np.pi * 1450.0 * t)).astype(np.float32)
    shaped_chime = shape_v0_sound(chime)
    self.assertGreater(float(np.sqrt(np.mean(shaped_chime ** 2))), 0.25)
    self.assertLessEqual(float(np.max(np.abs(shaped_chime))), 0.96)

    siren = (0.85 * np.sign(np.sin(2.0 * np.pi * 1316.0 * t))).astype(np.float32)
    shaped_siren = shape_v0_sound(siren)
    self.assertLessEqual(float(np.max(np.abs(shaped_siren))), 0.99)
    self.assertGreater(float(np.sqrt(np.mean(shaped_siren ** 2))), 0.75)

  def test_pairing_confirmation_60s_expiry_accepted(self):
    self.assertEqual(CONFIRM_SECONDS, 60.)
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      (root / "status.json").write_text(json.dumps({
        "phase": "confirm",
        "id": "req-1",
        "digits": "123456",
        "created": 100.0,
        "expires": 160.0,
      }))
      parsed = read_confirmation(root=root, now=105.0)
      self.assertIsNotNone(parsed)
      assert parsed is not None
      self.assertEqual(parsed["digits"], "123456")
      self.assertIsNone(read_confirmation(root=root, now=160.0))

  def test_soundd_offroad_param_key_is_valid(self):
    s = Soundd()
    self.assertIsInstance(s.params.get_bool("IsOffroad"), bool)

  def test_shape_v0_speech_attenuates_sub_resonance_and_caps_peak(self):
    t = np.arange(4800, dtype=np.float32) / 48000.0
    low = 0.85 * np.sin(2.0 * np.pi * 400.0 * t)
    shaped_low = shape_v0_speech(low)
    self.assertLess(float(np.max(np.abs(shaped_low))), 0.25)

    mid = 0.80 * np.sin(2.0 * np.pi * 1500.0 * t)
    shaped_mid = shape_v0_speech(mid)
    self.assertGreater(float(np.sqrt(np.mean(shaped_mid ** 2))), 0.45)
    self.assertLessEqual(float(np.max(np.abs(shaped_mid))), 0.85)

  def test_update_volume_ignores_alert_and_tail_feedback(self):
    s = Soundd()
    s.update_volume(AMBIENT_DB, 10.0)
    quiet_vol = s.current_volume

    s.current_alert = AudibleAlert.engage
    for i in range(10):
      s.update_volume(AMBIENT_DB + 45.0, 10.1 + i * 0.1)
    self.assertAlmostEqual(s.current_volume, quiet_vol, places=6)
    self.assertAlmostEqual(float(s.spl_filter_weighted.x), AMBIENT_DB, places=6)

    s.current_alert = AudibleAlert.none
    s.update_volume(AMBIENT_DB + 45.0, 11.0 + SOUND_FEEDBACK_HOLD_TIME - 0.05)
    self.assertAlmostEqual(s.current_volume, quiet_vol, places=6)

    s.update_volume(AMBIENT_DB + 30.0, 11.0 + SOUND_FEEDBACK_HOLD_TIME + 0.05)
    self.assertGreater(s.current_volume, quiet_vol)

  def test_pairing_speech_cache_key_and_empty_dir_stat_skip(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      ps = pairing_speech.PairingSpeech()
      ps._loaded = True
      ps.digits = {str(d): np.ones(4, dtype=np.float32) for d in range(10)}
      ps.instructions = {'compare': np.ones(4, dtype=np.float32), 'confirm_button': np.ones(4, dtype=np.float32)}

      real_stat = os.stat
      stat_paths: list[str] = []

      def tracking_stat(path, *args, **kwargs):
        stat_paths.append(str(path))
        return real_stat(path, *args, **kwargs)

      with mock.patch.object(pairing_speech, 'PAIRING', root), \
           mock.patch.object(pairing_speech.os, 'stat', side_effect=tracking_stat):
        # First call on empty dir stats dir + status.json + speech.json.
        ps.update(onroad=False, critical=False, now=100.0)
        self.assertEqual(len(stat_paths), 3)
        stat_paths.clear()

        # Subsequent call with unchanged empty dir stats ONLY the directory.
        ps.update(onroad=False, critical=False, now=100.1)
        self.assertEqual(stat_paths, [str(root)])

        # Write status.json while onroad=True: must NOT be played yet.
        (root / 'status.json').write_text(json.dumps({
          'phase': 'confirm', 'id': 'req-2', 'digits': '654321', 'created': 100.0, 'expires': 160.0,
        }))
        ps.update(onroad=True, critical=False, now=101.0)
        self.assertFalse(ps.playing)

        # Transition to onroad=False without modifying status.json: must read and play.
        ps.update(onroad=False, critical=False, now=101.1)
        self.assertTrue(ps.playing)
        self.assertEqual(ps.request_id, 'req-2')
