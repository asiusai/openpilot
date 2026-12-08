from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import apply_gas_override
from opendbc.car.structs import car

LongControlState = car.CarControl.Actuators.LongControlState


def car_control(long_active: bool) -> car.CarControl:
  CC = car.CarControl.new_message(enabled=True, latActive=True, longActive=long_active)
  CC.actuators.accel = -0.35 if long_active else 0.
  CC.actuators.steeringAngleDeg = 2.5
  CC.actuators.longControlState = LongControlState.pid if long_active else LongControlState.off
  return CC.as_reader()


class TestGasOverride(OpenpilotTestCase):
  def test_gas_releases_longitudinal_in_the_same_cycle(self):
    CC = apply_gas_override(car_control(True), car.CarState.new_message(gasPressed=True))
    assert not CC.longActive
    assert CC.cruiseControl.override
    assert CC.actuators.accel == 0.
    assert CC.actuators.longControlState == LongControlState.off
    # Steering and engagement stay
    assert CC.enabled and CC.latActive
    assert CC.actuators.steeringAngleDeg == 2.5

  @parameterized.expand([(True, False), (False, False), (False, True)])
  def test_other_commands_pass_unchanged(self, long_active, gas):
    CC = car_control(long_active)
    assert apply_gas_override(CC, car.CarState.new_message(gasPressed=gas)) is CC
