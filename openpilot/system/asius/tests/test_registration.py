import subprocess
import sys

from openpilot.system.asius import registration
from openpilot.system.athena import registration as athena_registration


def test_unregistered_id_equals_the_athena_value():
  assert registration.UNREGISTERED_DONGLE_ID == athena_registration.UNREGISTERED_DONGLE_ID


def test_registration_does_not_load_http_libraries():
  # The manager imports this module at each start. requests and jwt cost 0.3 s there.
  code = "import sys; import openpilot.system.asius.registration; print(sorted({'requests', 'jwt'} & set(sys.modules)))"
  assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "[]"
