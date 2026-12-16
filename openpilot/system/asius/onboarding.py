"""Device-owned app terms and training state."""
import threading

from openpilot.common.params import Params
from openpilot.common.version import terms_version, training_version


TERMS_URL = "https://asius.ai/terms-of-service"

# The app shows these pages before the first drive, as the comma four setup does.
TRAINING_PAGES = [
  {"id": "welcome", "kind": "info", "title": "Welcome to openpilot", "items": [
    "openpilot is a driver assistance system.",
    "It can assist with steering, accelerating, and braking.",
    "It works with an attentive driver, not without one. You must be ready to take over at all times.",
    "openpilot is not a self-driving car. You are fully responsible for driving the car.",
  ]},
  {"id": "engage", "kind": "info", "title": "Engaging openpilot", "items": [
    "Engage openpilot with your cruise control buttons.",
    "While engaged, you can override the accelerator and steering at any time.",
    "Disengage at any time by pressing the brake or your car's cancel button.",
    "See your car's manual for info and limits that may apply.",
  ], "link": {"label": "openpilot limitations", "url": "https://docs.comma.ai/limitations"}},
  {"id": "max-speed", "kind": "info", "title": "Adaptive cruise control", "items": [
    "On certain supported cars, openpilot controls your speed.",
    "openpilot uses your set speed as a maximum, not a target speed to drive.",
    "It can slow for curves, stop for stop signs, stop for red lights, and more.",
    "Adjust the max speed using your cruise control buttons.",
  ]},
  {"id": "lane-change", "kind": "info", "title": "Changing lanes", "items": [
    "openpilot can perform assisted lane changes.",
    "Above 20 mph (32 km/h), signal and nudge the wheel to initiate.",
    "Check the lane is clear. Once started, openpilot won't stop for other cars.",
  ]},
  {"id": "driver-monitoring", "kind": "cabin-check", "title": "Driver monitoring check", "items": [
    "openpilot uses the cabin camera to monitor driver attentiveness.",
    "If it does not have a clear view of the driver, unplug and remount.",
  ]},
  {"id": "cabin-data", "kind": "record-front", "title": "Cabin camera data", "items": [
    "Choose whether to record cabin video. It is optional.",
  ]},
]


def onboarding_content() -> dict:
  return {
    "terms": {"version": terms_version, "title": "openpilot terms", "url": TERMS_URL, "items": [
      "openpilot is open-source driver assistance software.",
      "Read and accept the Asius terms before you use it.",
    ]},
    "training": {"version": training_version, "pages": TRAINING_PAGES},
  }


def onboarding_status(params: Params) -> dict:
  accepted = params.get("HasAcceptedTerms") == terms_version
  trained = params.get("CompletedTrainingVersion") == training_version
  return {"termsVersion": terms_version, "trainingVersion": training_version,
          "termsAccepted": accepted, "trainingCompleted": trained, "complete": accepted and trained}


class Onboarding:
  def __init__(self, params=None):
    self.params = params if params is not None else Params()
    self.lock = threading.RLock()

  def parked(self):
    if not self.params.get_bool("IsOffroad"):
      raise PermissionError("Turn ignition off before completing setup")

  def accept(self, version: str):
    with self.lock:
      self.parked()
      if version != terms_version:
        raise ValueError("Terms changed; reload setup")
      self.params.put("HasAcceptedTerms", version, block=True)
      return onboarding_status(self.params)

  def complete(self, version: str, record_front: bool, share_data: bool):
    with self.lock:
      self.parked()
      if version != training_version or not onboarding_status(self.params)["termsAccepted"]:
        raise ValueError("Setup changed; reload terms and training")
      self.params.put_bool("RecordFront", record_front, block=True)
      self.params.put_bool("ShareDrivingData", share_data, block=True)
      self.params.put("CompletedTrainingVersion", version, block=True)
      return onboarding_status(self.params)

  def reset(self):
    with self.lock:
      self.parked()
      self.params.put("HasAcceptedTerms", "0", block=True)
      self.params.put("CompletedTrainingVersion", "0", block=True)
      return onboarding_status(self.params)
