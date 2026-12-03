from openpilot.common.params import Params
from openpilot.common.hardware import AGNOS, PC
from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.identity import get_device_identity, provision_agnos_identity

# The value of openpilot.system.athena.registration. That module loads the HTTP and
# JWT libraries, which this registration does not use: 0.3 s of each manager start.
UNREGISTERED_DONGLE_ID = "UnregisteredDevice"


def register(show_spinner=False) -> str | None:
  params = Params()
  try:
    if AGNOS and provision_agnos_identity():
      cloudlog.warning("created the device identity on /persist")
    dongle_id = get_device_identity()
  except Exception:
    dongle_id = UNREGISTERED_DONGLE_ID
    cloudlog.exception("failed to load ML-DSA-65 identity")

  if dongle_id:
    if params.get("DongleId") != dongle_id:
      params.put("DongleId", dongle_id, block=True)
    if dongle_id == UNREGISTERED_DONGLE_ID and not PC:
      # alertmanager loads opendbc.car and numpy: 0.3 s of each manager start. Load it only for the alert.
      from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
      set_offroad_alert("Offroad_UnregisteredHardware", True)
    else:
      params.remove("Offroad_UnregisteredHardware")
  return dongle_id


if __name__ == "__main__":
  print(register())
