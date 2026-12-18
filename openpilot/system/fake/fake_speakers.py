#!/usr/bin/env python3
"""Fake soundd: logs alert chimes, voice alerts, and pairing speech without opening ALSA/PortAudio."""
from __future__ import annotations

import signal
import time

from openpilot.cereal import messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.selfdrive.ui.voice_alerts import MESSAGES, alert_voice
from openpilot.system.asius.vamos import read_announcement, read_confirmation
from openpilot.system.fake.state import SPEAKER_LOG_FILE, SPEAKER_STATE_FILE, append_event, wall_time, write_snapshot


def main() -> None:
  done = False

  def handle_sig(signum, frame) -> None:
    nonlocal done
    done = True

  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  sm = messaging.SubMaster(["selfdriveState", "deviceState"])
  rk = Ratekeeper(20, print_delay_threshold=None)

  last_alert_sound = "none"
  last_voice_key: str | None = None
  last_confirm_id: str | None = None
  last_announce_id: str | None = None
  write_snapshot(SPEAKER_STATE_FILE, {"t": round(wall_time(), 3), "kind": "idle", "text": ""})

  def record(kind: str, **fields) -> None:
    entry = {"t": round(wall_time(), 3), "kind": kind, **fields}
    write_snapshot(SPEAKER_STATE_FILE, entry)
    append_event(SPEAKER_LOG_FILE, {"kind": kind, **fields})

  while not done:
    sm.update(0)
    now = time.monotonic()
    onroad = bool(sm.seen["deviceState"] and sm["deviceState"].started)

    if onroad and sm.updated["selfdriveState"]:
      state = sm["selfdriveState"]
      sound_name = str(state.alertSound)
      if sound_name != last_alert_sound:
        last_alert_sound = sound_name
        if sound_name != "none":
          record("chime", sound=sound_name, alertText1=state.alertText1, alertText2=state.alertText2)
      vkey = alert_voice(state)
      if vkey != last_voice_key:
        last_voice_key = vkey
        if vkey:
          text = MESSAGES.get(vkey, {}).get("text", vkey)
          record("voice", key=vkey, text=text)
    elif not onroad:
      last_alert_sound = "none"
      last_voice_key = None

    conf = read_confirmation(now=now)
    if conf and conf.get("id") != last_confirm_id:
      last_confirm_id = conf.get("id")
      record("pairing_code", digits=conf.get("digits", ""), text=f"Compare code {conf.get('digits', '')} and press the button to confirm.")

    ann = read_announcement(now=now)
    if ann and ann.get("id") != last_announce_id:
      last_announce_id = ann.get("id")
      record("pairing_announcement", outcome=ann.get("outcome", ""), text=f"Pairing {ann.get('outcome', '')}")

    rk.keep_time()


if __name__ == "__main__":
  main()
