"""Optional offline speech for the alerts normally shown on the device screen."""
import json
from pathlib import Path

from openpilot.common.basedir import BASEDIR

VOICE_DIR = Path(BASEDIR) / "openpilot/selfdrive/assets/sounds/voice"
MESSAGES = json.loads((VOICE_DIR / "messages.json").read_text())
EVENT_VOICES = {event: key for key, item in MESSAGES.items() for event in item.get("events", ())}
NO_ENTRY_VOICES = {event: key for key, item in MESSAGES.items() for event in item.get("no_entry", ())}
OFFROAD_VOICES = {param: key for key, item in MESSAGES.items() for param in item.get("offroad", ())}
PROCESS_VOICES = {"modeld": "model_error", "camerad": "camera_error"}
RETRIGGER_SECONDS = 30.
SPEECH_GAP_SECONDS = 2.


def alert_voice(state):
  # Empty engagement/disengagement alerts must not speak their event's no-entry reason.
  if state is None or state.alertSize == 0:
    return None
  event, _, alert_type = state.alertType.partition("/")
  if alert_type in ("enable", "userDisable"):
    return None
  # selfdrived selects noEntry only when an engagement attempt is refused.
  if alert_type == "noEntry" and event in NO_ENTRY_VOICES:
    return NO_ENTRY_VOICES[event]
  if event == "processNotRunning":
    for process in state.alertText2.split(", "):
      if process in PROCESS_VOICES:
        return PROCESS_VOICES[process]
  return EVENT_VOICES.get(event)
