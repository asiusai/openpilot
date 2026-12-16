import subprocess
from functools import cached_property

from openpilot.common.hardware.base import ThermalConfig, ThermalZone
from openpilot.common.hardware.comma.hardware import HardwareComma

# openpilot runs as the VamOS user program, without general sudo. Hardware changes go through the VamOS
# helpers in /etc/sudoers.d/program (VamOS docs/runtime.md, "Program helpers").
VAMOS_HARDWARE = ["sudo", "-n", "/usr/bin/vamos-hardware"]


class HardwareAsius(HardwareComma):
  @cached_property
  def amplifier(self):
    return None

  def get_device_type(self):
    return "v0"

  def get_serial(self):
    with open("/sys/devices/soc0/serial_number") as serial_file:
      return serial_file.read().strip()

  def get_thermal_config(self):
    return ThermalConfig(cpu=[ThermalZone(f"cpu{i}-thermal") for i in range(8)],
                         gpu=[ThermalZone("gpuss0-thermal"), ThermalZone("gpuss1-thermal")],
                         dsp=ThermalZone("nspss0-thermal"),
                         memory=ThermalZone("ddr-thermal"))

  def set_power_save(self, powersave_enabled):
    # Big CPUs, governors, idle latency of the DSP and model CPUs, and the DSP and camera IRQs.
    subprocess.run([*VAMOS_HARDWARE, "power-save", "on" if powersave_enabled else "off"], check=True)

  def initialize_hardware(self):
    subprocess.run([*VAMOS_HARDWARE, "initialize"], check=True)

  def reset_internal_panda(self):
    subprocess.run([*VAMOS_HARDWARE, "panda-reset"], check=True)

  def recover_internal_panda(self):
    subprocess.run([*VAMOS_HARDWARE, "panda-reset", "--bootloader"], check=True)
