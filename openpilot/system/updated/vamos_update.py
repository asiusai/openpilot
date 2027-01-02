import json
import re
from collections.abc import Callable
from pathlib import Path

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.system.asius.vamos import vamos_request

VAMOS_UPDATE = Path("/usr/bin/vamos-update")


def vamos_update_supported() -> bool:
  return VAMOS_UPDATE.is_file()


def run_vamos_update(manifest_path: Path) -> str:
  params = Params()
  progress = 0
  last_written_progress = -1

  def handle_progress(event: dict) -> None:
    nonlocal progress, last_written_progress
    line = str(event.get("line", ""))
    cloudlog.info(line)
    match = re.search(r"vamos-update: (system|esp): (\d+)%", line)
    if match is not None:
      image, image_progress = match.group(1), int(match.group(2))
      estimated = int(image_progress * 0.45) if image == "system" else 90 + int(image_progress * 0.05)
      progress = max(progress, estimated)
    elif "vamos-update: verifying system from disk" in line:
      progress = max(progress, 45)
    elif "vamos-update: writing esp " in line:
      progress = max(progress, 90)
    elif "vamos-update: verifying esp from disk" in line:
      progress = max(progress, 95)
    if progress != last_written_progress:
      params.put("UpdaterProgress", progress, block=True)
      last_written_progress = progress

  result = vamos_request(
    "osUpdate",
    {"action": "install", "manifest": str(manifest_path)},
    timeout=600.0,
    on_progress=handle_progress,
  )
  params.put("UpdaterProgress", 98, block=True)
  return str(result.get("output", ""))


def prepare_vamos_update(staged_dir: str, current_version: str,
                         set_consistent_flag: Callable[[bool], None]) -> bool:
  manifest_path = Path(staged_dir) / "openpilot/system/hardware/v0/vamos.json"
  with manifest_path.open() as manifest_file:
    updated_version = str(json.load(manifest_file)["version"])

  cloudlog.info(f"vamOS version check: {current_version} vs {updated_version}")
  if current_version == updated_version:
    return False

  # Keep the openpilot update unbootable until both inactive-slot images have
  # been written and verified. Trial activation happens only after finalization.
  set_consistent_flag(False)
  cloudlog.info(f"Beginning background installation for vamOS {updated_version}")
  run_vamos_update(manifest_path)
  return True
