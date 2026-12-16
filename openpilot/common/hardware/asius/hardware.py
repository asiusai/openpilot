import subprocess
from functools import cached_property
from pathlib import Path

from openpilot.common.hardware.base import ThermalConfig, ThermalZone
from openpilot.common.utils import sudo_write
from openpilot.common.hardware.asius.gpu import GpuUsage
from openpilot.common.hardware.comma.hardware import HardwareComma, affine_irq

# The NPU models wait on CPU 7 for the DSP, and the reply interrupt of the DSP (ipcc) runs on CPU 0. Deep idle states take
# 1.4-2.4 ms to exit and made each model call 0.6 to 1 ms longer. Onroad these CPUs only use WFI: 100 us is above its exit latency.
MODEL_CPU, DSP_IRQ_CPU = 7, 0


def set_resume_latency(cpu: int, microseconds: int) -> None:
  """0: no limit"""
  path = f"/sys/devices/system/cpu/cpu{cpu}/power/pm_qos_resume_latency_us"
  subprocess.run(["sudo", "tee", path], input=str(microseconds).encode(), stdout=subprocess.DEVNULL, check=True)


class HardwareAsius(HardwareComma):
  @cached_property
  def gpu_usage(self):
    return GpuUsage()

  def get_gpu_usage_percent(self):
    return self.gpu_usage.read()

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
    subprocess.run(["sudo", "/usr/bin/vamos-hardware", "gpu-power-save", "on" if powersave_enabled else "off"], check=True)
    super().set_power_save(powersave_enabled)
    if not powersave_enabled:
      # The comma code sets policy0 and policy4. The Dragon has a third frequency domain: give it the same governor and cap.
      for policy in Path('/sys/devices/system/cpu/cpufreq').glob('policy*'):
        if policy.name not in ('policy0', 'policy4'):
          sudo_write('performance', str(policy / 'scaling_governor'))
          sudo_write('1689600', str(policy / 'scaling_max_freq'))
    for cpu in (DSP_IRQ_CPU, MODEL_CPU):
      set_resume_latency(cpu, 0 if powersave_enabled else 100)
    if not powersave_enabled:
      affine_irq(DSP_IRQ_CPU, "ipcc_0")
      # Mainline CAMSS uses different IRQ names from AGNOS. Keep camera work
      # on camerad's core after the big CPUs come online.
      for action in ("ac4a000.cci", "ac4b000.cci"):
        affine_irq(6, action)
      for i in range(5):
        affine_irq(6, f"acb3000.isp_msm_csid{i}")
        affine_irq(6, f"acb3000.isp_msm_vfe{i}")

  def initialize_hardware(self):
    subprocess.run(["sudo", "/usr/bin/vamos-hardware", "initialize"], check=True)

  def reset_internal_panda(self):
    subprocess.run(["sudo", "/usr/bin/vamos-hardware", "panda-reset"], check=True)

  def recover_internal_panda(self):
    subprocess.run(["sudo", "/usr/bin/vamos-hardware", "panda-reset", "--bootloader"], check=True)
