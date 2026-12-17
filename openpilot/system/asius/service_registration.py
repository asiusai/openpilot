"""Storage host selection and Asius service registration."""
from __future__ import annotations

import json
import re

import requests

from openpilot.common.params import Params
from openpilot.system.asius.service_hosts import api_origin, service_host
from openpilot.system.asius.vamos import device_keys

SERVICE_TERMS = "2026-12-15"
HOSTED_API_ORIGIN = "https://api.asius.ai"
HOSTED_STORAGE_ORIGIN = "https://storage.asius.ai"
REGISTRATION_ERRORS = {
  "rate_limited": "Too many activation attempts. Please retry later.",
  "forbidden": "Service activation was refused. Try again.",
  "clock_skew": "The device clock is wrong. Connect the device to the internet and try again.",
  "verification_required": "Complete the verification in the app, then try again.",
  "verification_failed": "The verification failed or expired. Try again.",
  "unavailable": "Asius services are unavailable. Please retry.",
}
# Turnstile tokens: printable ASCII. The API refuses longer tokens.
VERIFICATION = re.compile(r"[\x21-\x7e]{1,2048}")


def _register_service(origin: str, terms: str, verification: str | None = None) -> None:
  if terms != SERVICE_TERMS:
    raise ValueError("Service terms changed. Update the app and the device.")
  if verification is not None and not VERIFICATION.fullmatch(verification):
    raise ValueError("Invalid verification token")
  body = json.dumps({"terms": terms}, separators=(",", ":")).encode()
  keys = device_keys()
  url = f"{origin}/v1/devices/{keys.identity}/registration"
  authorization = keys.authorization("POST", url, body)
  headers = {"authorization": authorization, "content-type": "application/json"}
  # The device signs the body. The Turnstile token from the app goes in its own header (API README, "Registration").
  if verification:
    headers["asius-turnstile-token"] = verification
  try:
    response = requests.post(url, data=body, headers=headers, timeout=20)
  except requests.RequestException as error:
    raise RuntimeError("Cannot reach Asius services. Connect the device to the internet and try again.") from error
  if response.ok:
    return
  code = None
  try:
    payload = response.json()
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
      code = payload["error"].get("code")
  except ValueError:
    pass
  raise RuntimeError(REGISTRATION_ERRORS.get(code or "", "Cannot enable services. Please retry."))


def set_storage_host(storage: str, terms: str | None = None, params=None, verification: str | None = None) -> dict:
  params = params if params is not None else Params()
  storage = service_host(storage, 'https')
  if terms is not None:
    reg_origin = HOSTED_API_ORIGIN if storage == HOSTED_STORAGE_ORIGIN else api_origin()
    _register_service(reg_origin, terms, verification)
  # An empty URL disables uploads. Disable them before the host changes.
  params.put_bool('StorageUploadEnabled', False, block=True)
  params.put('StorageHost', storage, block=True)
  params.put_bool('StorageUploadEnabled', bool(storage), block=True)
  return {'storage': storage}
