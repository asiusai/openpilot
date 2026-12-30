import math
import threading

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log, messaging
from openpilot.cereal.messaging import SubMaster, PubMaster
from openpilot.selfdrive.ui.soundd import (
  AMBIENT_DB,
  DB_SCALE,
  MAX_VOLUME,
  MIN_VOLUME,
  OFFROAD_SPEECH_VOLUME,
  SELFDRIVE_STATE_TIMEOUT,
  VOLUME_BASE,
  Soundd,
  check_selfdrive_timeout_alert,
)

AudibleAlert = log.SelfdriveState.AudibleAlert


class TestSoundd(OpenpilotTestCase):
  def test_check_selfdrive_timeout_alert(self, mocker):
    sm = SubMaster(['selfdriveState'])
    pm = PubMaster(['selfdriveState'])

    cs = messaging.new_message('selfdriveState')
    cs.selfdriveState.enabled = True
    threading.Timer(0.01, pm.send, args=("selfdriveState", cs)).start()
    sm.update(100)
    assert sm.updated['selfdriveState']

    sm.recv_time['selfdriveState'] = 0
    clock = mocker.patch("openpilot.selfdrive.ui.soundd.time.monotonic", return_value=SELFDRIVE_STATE_TIMEOUT)
    assert not check_selfdrive_timeout_alert(sm)

    clock.return_value = SELFDRIVE_STATE_TIMEOUT + 0.1
    assert check_selfdrive_timeout_alert(sm)

    clock.return_value = SELFDRIVE_STATE_TIMEOUT + 10
    assert not check_selfdrive_timeout_alert(sm)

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

  # TODO: add test with micd for checking that soundd actually outputs sounds
