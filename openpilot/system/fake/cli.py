#!/usr/bin/env python3
"""CLI for controlling fake hardware and car services on an Asius Dragon.

Run on the Dragon:
  python3 /data/openpilot/openpilot/system/fake/cli.py <command> [args...]
Or from the host PC:
  ./tools/fake-dragon <command> [args...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly by file path without PYTHONPATH.
if __package__ in (None, ""):
  sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from openpilot.system.fake.state import (
  FLAG_FILE,
  LED_LOG_FILE,
  LED_STATE_FILE,
  SPEAKER_LOG_FILE,
  SPEAKER_STATE_FILE,
  load_state,
  read_tail,
  reset_state,
  update_state,
)


def _read_json(path: Path) -> Any:
  try:
    return json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return None


def _restart_openpilot() -> None:
  svc = "/var/service/stack"
  if os.path.exists(svc):
    subprocess.run(["sudo", "sv", "restart", svc], check=False)
    print(f"restarted {svc}")
    return
  print("no /var/service/stack found; restart openpilot manually")


def _pairing_active() -> bool | None:
  path = Path("/run/vamos/vamosd/settings/BluetoothPairingUntil")
  try:
    raw = subprocess.check_output(["sudo", "-n", "cat", str(path)], stderr=subprocess.DEVNULL, text=True).strip()
    until = json.loads(raw)
    return isinstance(until, (int, float)) and until > time.monotonic()
  except Exception:
    return None


def _openpilot_user() -> str:
  return "vamos"


def _run_button(action: str) -> int:
  py = "/usr/local/venv/bin/python" if os.path.exists("/usr/local/venv/bin/python") else sys.executable
  if action == "press":
    code = """
import json, socket, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.settimeout(0.5)
s.sendto(json.dumps({'action': 'press', 'started': time.monotonic()}).encode(), '/run/vamos/vamosd/pairing/button.sock')
print('sent short press to button.sock')
""".strip()
    return subprocess.run(["sudo", "-u", "vamosd", py, "-c", code], check=False).returncode

  if action == "confirm":
    code = """
import json, socket, time
from pathlib import Path
p = Path('/run/vamos/vamosd/pairing/status.json')
st = json.loads(p.read_text()) if p.exists() else None
assert st and st.get('phase') == 'confirm', 'no pending pairing confirmation'
created = float(st['created'])
need = 3.15 - (time.monotonic() - created)
if need > 0:
  time.sleep(need)
now = time.monotonic()
started = max(created, now - 3.15)
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.settimeout(0.5)
s.sendto(json.dumps({'action': 'hold', 'started': started}).encode(), '/run/vamos/vamosd/pairing/button.sock')
d = st.get('digits', '')
print(f'confirmed pairing code {d} (hold {now - started:.2f}s)')
""".strip()
    return subprocess.run(["sudo", "-u", "vamosd", py, "-c", code], check=False).returncode

  if action == "hold":
    # If a pairing confirmation is already pending, approve it instead of re-opening pairing mode.
    if subprocess.run(["sudo", "-n", "test", "-f", "/run/vamos/vamosd/pairing/status.json"], check=False).returncode == 0:
      return _run_button("confirm")
    # Send through button.sock first so the running vamosd daemon handles the hold and wakes
    # keep_advertising() immediately (otherwise BLE advertisement refresh can wait up to 60 s).
    sock_code = """
import json, socket, time
from pathlib import Path
p = Path('/run/vamos/vamosd/pairing/button.sock')
assert p.exists(), 'button.sock missing'
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.settimeout(0.5)
s.sendto(json.dumps({'action': 'hold', 'started': time.monotonic() - 3.15}).encode(), str(p))
deadline = time.monotonic() + 0.8
until_file = Path('/run/vamos/vamosd/settings/BluetoothPairingUntil')
while time.monotonic() < deadline:
  try:
    if float(json.loads(until_file.read_text().strip())) > time.monotonic():
      print('opened BLE pairing mode (120 s)')
      raise SystemExit(0)
  except Exception:
    pass
  time.sleep(0.05)
raise SystemExit(1)
""".strip()
    res = subprocess.run(["sudo", "-u", "vamosd", py, "-c", sock_code], stderr=subprocess.DEVNULL, check=False)
    if res.returncode == 0:
      return 0
    code = """
import sys
sys.path.insert(0, '/usr/lib/vamos/..')
from vamos.vamosd.pairing_mode import enable_pairing_mode
enable_pairing_mode()
print('opened BLE pairing mode (120 s)')
""".strip()
    res = subprocess.run(["sudo", "-u", "vamosd", py, "-c", code], stderr=subprocess.DEVNULL, check=False)
    if res.returncode == 0:
      return 0
    fallback = """
import json, os, secrets, time
from pathlib import Path
now = time.monotonic()
sdir = Path('/run/vamos/vamosd/settings')
sdir.mkdir(parents=True, exist_ok=True)
(sdir / 'BluetoothPairingUntil').write_text(str(int(now) + 120))
pdir = Path('/run/vamos/vamosd/pairing')
pdir.mkdir(parents=True, exist_ok=True)
speech = pdir / 'speech.json'
speech.write_text(json.dumps({'id': secrets.token_hex(16), 'outcome': 'started', 'created': now, 'expires': now + 8.0}))
os.chmod(speech, 0o644)
print('opened BLE pairing mode (120 s)')
""".strip()
    return subprocess.run(["sudo", "-u", "vamosd", py, "-c", fallback], check=False).returncode

  if action == "status":
    print(f"pairing: {'OPEN' if _pairing_active() else 'closed'}")
    for name in ("status.json", "speech.json"):
      try:
        raw = subprocess.check_output(["sudo", "-n", "cat", f"/run/vamos/vamosd/pairing/{name}"], stderr=subprocess.DEVNULL, text=True).strip()
        print(f"{name}: {raw}")
      except Exception:
        pass
    return 0

  print(f"unknown button action: {action}", file=sys.stderr)
  return 1


def cmd_setup(args: argparse.Namespace) -> int:
  user = _openpilot_user()
  py = "/usr/local/venv/bin/python" if os.path.exists("/usr/local/venv/bin/python") else sys.executable
  if args.action == "complete":
    code = (
      "from openpilot.common.params import Params; "
      + "from openpilot.system.asius.onboarding import onboarding_status; "
      + "p = Params(); st = onboarding_status(p); "
      + "p.put('HasAcceptedTerms', st['termsVersion']); "
      + "p.put('CompletedTrainingVersion', st['trainingVersion']); "
      + "p.put_bool('OpenpilotEnabledToggle', True); "
      + "tv, tr = st['termsVersion'], st['trainingVersion']; "
      + "print(f'setup complete (terms={tv}, training={tr})')"
    )
  else:
    code = (
      "from openpilot.common.params import Params; "
      + "p = Params(); p.put('HasAcceptedTerms', '0'); "
      + "p.put('CompletedTrainingVersion', '0'); "
      + "print('setup reset (terms=0, training=0)')"
    )
  env_cmd = f"cd /data/openpilot && PYTHONPATH=/data/openpilot {py} -c \"{code}\""
  return subprocess.run(["sudo", "-u", user, "bash", "-lc", env_cmd], check=False).returncode


def _fmt_time(ts: float) -> str:
  return time.strftime("%H:%M:%S", time.localtime(ts))


def cmd_enable(args: argparse.Namespace) -> int:
  subprocess.run(["sudo", "touch", str(FLAG_FILE)], check=True)
  print(f"fake hardware enabled ({FLAG_FILE})")
  if not args.no_restart:
    _restart_openpilot()
  return 0


def cmd_disable(args: argparse.Namespace) -> int:
  subprocess.run(["sudo", "rm", "-f", str(FLAG_FILE)], check=True)
  print(f"fake hardware disabled (removed {FLAG_FILE})")
  if not args.no_restart:
    _restart_openpilot()
  return 0


def cmd_status(args: argparse.Namespace) -> int:
  st = load_state()
  leds = _read_json(LED_STATE_FILE)
  spk = _read_json(SPEAKER_STATE_FILE)
  if args.json:
    print(json.dumps({"enabled": FLAG_FILE.exists(), "pairing_active": _pairing_active(), "state": st, "leds": leds, "speaker": spk}, indent=2))
    return 0
  p, c, sd, drv, cal, g, cam = st["panda"], st["car"], st["selfdrive"], st["driver"], st["calibration"], st["gps"], st["camera"]
  print(f"fake_mode:  {'ON' if FLAG_FILE.exists() else 'OFF'} ({FLAG_FILE})")
  p_state = "connected" if p["connected"] else "DISCONNECTED"
  volts, amps = p["voltage_mv"] / 1000, p["current_ma"] / 1000
  print(f"panda:      {p_state} ({p['type']}, {volts:.2f}V, {amps:.2f}A, safety={p['safety_model']}, fault={p['fault_status']})")
  ign = "ON" if (p["ignition_line"] or p["ignition_can"]) else "OFF"
  print(f"ignition:   {ign} (line={p['ignition_line']}, can={p['ignition_can']}, controlsAllowed={p['controls_allowed']})")
  print(f"car:        {c['fingerprint']} | gear={c['gear']} | {c['speed_kph']:.1f} kph | cruise={c['cruise_kph']:.1f} kph | steer={c['steering_torque']:+.2f}")
  print(f"selfdrive:  state={sd['state']} enabled={sd['enabled']} active={sd['active']} engageable={sd['engageable']}")
  if sd["alert_size"] != "none" or sd["alert_text1"]:
    print(f"alert:      [{sd['alert_status']}/{sd['alert_size']}] {sd['alert_text1']} — {sd['alert_text2']} (sound={sd['alert_sound']})")
  if sd["events"]:
    print(f"events:     {', '.join(sd['events'])}")
  face = "yes" if drv["face_detected"] else "NO"
  print(f"driver:     face={face} distracted={drv['distracted']} awareness={drv['awareness_percent']}% alert={drv['alert_level']}")
  print(f"cal:        {cal['status']} ({cal['percent']:.0f}%)")
  g_mode, g_fix = g.get("mode", "track"), "yes" if g["has_fix"] else "NO"
  print(f"gps:        mode={g_mode} fix={g_fix} ({g['lat']:.5f}, {g['lon']:.5f}) bearing={g['bearing']:.0f} auto_move={g['auto_move']}")
  print(f"camera:     mode={cam['mode']} brightness={cam['brightness']} dropped={cam['dropped']}")
  print(f"leds:       {leds['label'] if leds else 'unknown'}")
  if spk:
    print(f"speaker:    [{spk.get('kind')}] {spk.get('text') or spk.get('sound') or ''}")
  pairing = _pairing_active()
  if pairing is not None:
    print(f"pairing:    {'OPEN' if pairing else 'closed'}")
  return 0


def cmd_reset(_args: argparse.Namespace) -> int:
  reset_state()
  print("reset fake state to defaults")
  return 0


def cmd_ignition(args: argparse.Namespace) -> int:
  on = args.value == "on"
  patch: dict[str, Any] = {"panda": {"ignition_line": on, "ignition_can": False}}
  if not on:
    patch["panda"]["controls_allowed"] = False
    patch["selfdrive"] = {
      "enabled": False,
      "active": False,
      "state": "disabled",
      "alert_size": "none",
      "alert_text1": "",
      "alert_text2": "",
      "alert_sound": "none",
    }
    patch["car"] = {"speed_kph": 0.0, "gear": "park", "steering_torque": 0.0}
  update_state(patch)
  print(f"ignition -> {'ON' if on else 'OFF'}")
  return 0


def cmd_engage(args: argparse.Namespace) -> int:
  st = load_state()
  if not (st["panda"]["ignition_line"] or st["panda"]["ignition_can"]) and not args.force:
    update_state({"panda": {"ignition_line": True}})
  now = time.monotonic()
  car_patch: dict[str, Any] = {"gear": "drive"}
  if st["car"]["speed_kph"] == 0.0:
    car_patch["speed_kph"] = 60.0
  patch: dict[str, Any] = {
    "panda": {"controls_allowed": True},
    "car": car_patch,
    "selfdrive": {
      "enabled": True,
      "active": True,
      "engageable": True,
      "state": "enabled",
      "alert_sound": "engage",
      "sound_seq": int(st["selfdrive"].get("sound_seq", 0)) + 1,
      "sound_until": now + 0.6,
    },
  }
  update_state(patch)
  print("engaged openpilot (controlsAllowed=True)")
  return 0


def cmd_disengage(_args: argparse.Namespace) -> int:
  st = load_state()
  now = time.monotonic()
  update_state({
    "panda": {"controls_allowed": False},
    "selfdrive": {
      "enabled": False,
      "active": False,
      "state": "disabled",
      "alert_sound": "disengage",
      "sound_seq": int(st["selfdrive"].get("sound_seq", 0)) + 1,
      "sound_until": now + 0.6,
    },
  })
  print("disengaged openpilot (controlsAllowed=False)")
  return 0


def cmd_speed(args: argparse.Namespace) -> int:
  st = load_state()
  kph = max(0.0, float(args.kph))
  car_patch: dict[str, Any] = {"speed_kph": kph}
  if kph > 0 and st["car"]["gear"] == "park":
    car_patch["gear"] = "drive"
  update_state({"car": car_patch})
  print(f"speed -> {kph:.1f} kph")
  return 0


def cmd_cruise(args: argparse.Namespace) -> int:
  kph = max(0.0, float(args.kph))
  update_state({"car": {"cruise_kph": kph}})
  print(f"cruise -> {kph:.1f} kph")
  return 0


def cmd_gear(args: argparse.Namespace) -> int:
  patch: dict[str, Any] = {"car": {"gear": args.gear}}
  if args.gear == "park":
    patch["car"]["speed_kph"] = 0.0
  update_state(patch)
  print(f"gear -> {args.gear}")
  return 0


def cmd_steer(args: argparse.Namespace) -> int:
  val = max(-1.0, min(1.0, float(args.torque)))
  update_state({"car": {"steering_torque": val}})
  print(f"steering_torque -> {val:+.2f}")
  return 0


def cmd_car(args: argparse.Namespace) -> int:
  fp = args.fingerprint.strip()
  brand = args.brand or (fp.split("_", 1)[0].lower() if fp else "mock")
  update_state({"car": {"fingerprint": fp, "brand": brand}})
  print(f"car -> {fp} (brand={brand})")
  return 0


def cmd_blinker(args: argparse.Namespace) -> int:
  left = args.side in ("left", "both")
  right = args.side in ("right", "both")
  update_state({"car": {"left_blinker": left, "right_blinker": right}})
  print(f"blinker -> {args.side}")
  return 0


def cmd_pedal(args: argparse.Namespace) -> int:
  on = args.value == "on"
  key = {"gas": "gas_pressed", "brake": "brake_pressed", "steer": "steering_pressed"}[args.pedal]
  update_state({"car": {key: on}})
  print(f"{key} -> {on}")
  return 0


def cmd_alert(args: argparse.Namespace) -> int:
  if args.text1 == "clear" and not args.text2:
    update_state({"selfdrive": {"alert_text1": "", "alert_text2": "", "alert_size": "none", "alert_status": "normal", "alert_sound": "none", "alert_type": ""}})
    print("alert cleared")
    return 0
  update_state({
    "selfdrive": {
      "alert_text1": args.text1,
      "alert_text2": args.text2 or "",
      "alert_status": args.status,
      "alert_size": args.size,
      "alert_sound": args.sound,
      "alert_type": args.type or "",
      "sound_until": 0.0,
    },
  })
  print(f"alert -> [{args.status}/{args.size}] {args.text1} | {args.text2 or ''} (sound={args.sound})")
  return 0


def cmd_event(args: argparse.Namespace) -> int:
  st = load_state()
  events = list(st["selfdrive"].get("events") or [])
  if args.action == "clear":
    events = []
  elif args.action == "add":
    if not args.name:
      print("event name required", file=sys.stderr)
      return 1
    if args.name not in events:
      events.append(args.name)
  elif args.action == "remove":
    if args.name in events:
      events.remove(args.name)
  update_state({"selfdrive": {"events": events}})
  print(f"events -> {events}")
  return 0


def cmd_panda(args: argparse.Namespace) -> int:
  act = args.action
  if act == "connect":
    update_state({"panda": {"connected": True}})
  elif act == "disconnect":
    update_state({"panda": {"connected": False}})
  elif act == "voltage":
    update_state({"panda": {"voltage_mv": int(round(float(args.value) * 1000))}})
  elif act == "current":
    update_state({"panda": {"current_ma": int(round(float(args.value) * 1000))}})
  elif act == "fault":
    fault_map = {"none": "none", "temp": "faultTemp", "perm": "faultPerm", "faultTemp": "faultTemp", "faultPerm": "faultPerm"}
    update_state({"panda": {"fault_status": fault_map[args.value]}})
  elif act == "safety":
    update_state({"panda": {"safety_model": args.value}})
  elif act == "type":
    update_state({"panda": {"type": args.value}})
  elif act == "fan":
    update_state({"panda": {"fan_power": max(0, min(100, int(args.value)))}})
  print(f"panda {act} -> {args.value or 'ok'}")
  return 0


def cmd_driver(args: argparse.Namespace) -> int:
  act = args.action
  if act == "face":
    update_state({"driver": {"face_detected": args.value == "on"}})
  elif act == "distracted":
    update_state({"driver": {"distracted": args.value == "on"}})
  elif act == "awareness":
    update_state({"driver": {"awareness_percent": max(0, min(100, int(args.value)))}})
  elif act == "alert":
    level_map = {"0": "none", "1": "one", "2": "two", "3": "three", "none": "none", "one": "one", "two": "two", "three": "three"}
    update_state({"driver": {"alert_level": level_map[args.value]}})
  print(f"driver {act} -> {args.value}")
  return 0


def cmd_calibration(args: argparse.Namespace) -> int:
  if args.value in ("uncalibrated", "calibrated", "invalid", "recalibrating"):
    update_state({"calibration": {"status": args.value}})
    print(f"calibration status -> {args.value}")
  else:
    pct = max(0.0, min(100.0, float(args.value)))
    status = "calibrated" if pct >= 100.0 else "uncalibrated"
    update_state({"calibration": {"percent": pct, "status": status}})
    print(f"calibration -> {pct:.0f}% ({status})")
  return 0


def cmd_gps(args: argparse.Namespace) -> int:
  if args.lat == "track":
    update_state({"gps": {"mode": "track", "has_fix": True, "connected": True}})
    print("gps mode -> track")
    return 0
  if args.lon is None:
    print("gps requires a second argument (e.g. gps mode track, gps fix on, or gps <lat> <lon>)", file=sys.stderr)
    return 1
  if args.lat == "mode":
    if args.lon not in ("track", "fixed"):
      print("gps mode must be 'track' or 'fixed'", file=sys.stderr)
      return 1
    update_state({"gps": {"mode": args.lon}})
    print(f"gps mode -> {args.lon}")
    return 0
  if args.lat == "fix":
    update_state({"gps": {"has_fix": args.lon == "on"}})
    print(f"gps fix -> {args.lon}")
    return 0
  if args.lat == "drive":
    update_state({"gps": {"auto_move": args.lon == "on"}})
    print(f"gps auto_move -> {args.lon}")
    return 0
  patch: dict[str, Any] = {"mode": "fixed", "lat": float(args.lat), "lon": float(args.lon), "has_fix": True, "connected": True}
  if args.bearing is not None:
    patch["bearing"] = float(args.bearing)
  if args.alt is not None:
    patch["alt"] = float(args.alt)
  if args.accuracy is not None:
    patch["accuracy"] = float(args.accuracy)
  update_state({"gps": patch})
  print(f"gps -> ({patch['lat']:.5f}, {patch['lon']:.5f})")
  return 0


def cmd_camera(args: argparse.Namespace) -> int:
  act = args.action
  if act in ("video", "pattern", "black", "frozen"):
    update_state({"camera": {"mode": act, "enabled": True}})
    print(f"camera mode -> {act}")
  elif act == "brightness":
    update_state({"camera": {"brightness": max(0, min(255, int(args.value)))}})
    print(f"camera brightness -> {args.value}")
  elif act == "drop":
    dropped = [] if args.value == "none" else [v.strip() for v in args.value.split(",") if v.strip()]
    update_state({"camera": {"dropped": dropped}})
    print(f"camera dropped -> {dropped}")
  return 0


def cmd_mic(args: argparse.Namespace) -> int:
  update_state({"mic": {"db": float(args.db)}})
  print(f"mic -> {float(args.db):.1f} dB")
  return 0


def cmd_leds(args: argparse.Namespace) -> int:
  cur = _read_json(LED_STATE_FILE)
  print("current:", json.dumps(cur))
  for row in read_tail(LED_LOG_FILE, args.tail):
    print(f"  {_fmt_time(row['t'])}  {row.get('label')}")
  return 0


def cmd_speaker(args: argparse.Namespace) -> int:
  cur = _read_json(SPEAKER_STATE_FILE)
  print("current:", json.dumps(cur))
  for row in read_tail(SPEAKER_LOG_FILE, args.tail):
    detail = row.get("text") or row.get("sound") or ""
    print(f"  {_fmt_time(row['t'])}  [{row.get('kind')}] {detail}")
  return 0


def cmd_set(args: argparse.Namespace) -> int:
  parts = args.key.split(".")
  if len(parts) != 2:
    print("use section.key (e.g. car.door_open true)", file=sys.stderr)
    return 1
  try:
    val = json.loads(args.value)
  except ValueError:
    val = args.value
  update_state({parts[0]: {parts[1]: val}})
  print(f"{args.key} -> {val!r}")
  return 0


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(prog="fake-dragon", description="Control Asius fake hardware and car services")
  sub = p.add_subparsers(dest="cmd", required=True)

  s = sub.add_parser("enable", help="Enable fake hardware mode")
  s.add_argument("--no-restart", action="store_true")
  s.set_defaults(fn=cmd_enable)

  s = sub.add_parser("disable", help="Disable fake hardware mode")
  s.add_argument("--no-restart", action="store_true")
  s.set_defaults(fn=cmd_disable)

  s = sub.add_parser("status", help="Show fake state, LEDs, and speaker")
  s.add_argument("--json", action="store_true")
  s.set_defaults(fn=cmd_status)

  s = sub.add_parser("reset", help="Reset fake state to defaults")
  s.set_defaults(fn=cmd_reset)

  s = sub.add_parser("ignition", help="Turn ignition on or off")
  s.add_argument("value", choices=["on", "off"])
  s.set_defaults(fn=cmd_ignition)

  s = sub.add_parser("engage", help="Engage openpilot")
  s.add_argument("--force", action="store_true", help="Do not auto-turn ignition on")
  s.set_defaults(fn=cmd_engage)

  s = sub.add_parser("disengage", help="Disengage openpilot")
  s.set_defaults(fn=cmd_disengage)

  s = sub.add_parser("speed", help="Set car speed in km/h")
  s.add_argument("kph")
  s.set_defaults(fn=cmd_speed)

  s = sub.add_parser("cruise", help="Set cruise speed in km/h")
  s.add_argument("kph")
  s.set_defaults(fn=cmd_cruise)

  s = sub.add_parser("gear", help="Set gear shifter")
  s.add_argument("gear", choices=["unknown", "park", "drive", "neutral", "reverse", "sport", "low"])
  s.set_defaults(fn=cmd_gear)

  s = sub.add_parser("steer", help="Set steering torque (-1.0 to 1.0)")
  s.add_argument("torque")
  s.set_defaults(fn=cmd_steer)

  s = sub.add_parser("car", help="Set car fingerprint (e.g. TESLA_MODEL_3)")
  s.add_argument("fingerprint")
  s.add_argument("--brand")
  s.set_defaults(fn=cmd_car)

  s = sub.add_parser("blinker", help="Set turn signals")
  s.add_argument("side", choices=["left", "right", "both", "off"])
  s.set_defaults(fn=cmd_blinker)

  s = sub.add_parser("pedal", help="Set pedal or steering override")
  s.add_argument("pedal", choices=["gas", "brake", "steer"])
  s.add_argument("value", choices=["on", "off"])
  s.set_defaults(fn=cmd_pedal)

  s = sub.add_parser("alert", help="Show or clear an alert (alert clear)")
  s.add_argument("text1")
  s.add_argument("text2", nargs="?")
  s.add_argument("--status", choices=["normal", "userPrompt", "critical"], default="userPrompt")
  s.add_argument("--size", choices=["small", "mid", "full"], default="mid")
  s.add_argument("--sound", default="prompt")
  s.add_argument("--type", default="")
  s.set_defaults(fn=cmd_alert)

  s = sub.add_parser("event", help="Add, remove, or clear onroadEvents")
  s.add_argument("action", choices=["add", "remove", "clear"])
  s.add_argument("name", nargs="?")
  s.set_defaults(fn=cmd_event)

  s = sub.add_parser("panda", help="Control fake panda")
  s.add_argument("action", choices=["connect", "disconnect", "voltage", "current", "fault", "safety", "type", "fan"])
  s.add_argument("value", nargs="?")
  s.set_defaults(fn=cmd_panda)

  s = sub.add_parser("driver", help="Control driver monitoring state")
  s.add_argument("action", choices=["face", "distracted", "awareness", "alert"])
  s.add_argument("value")
  s.set_defaults(fn=cmd_driver)

  s = sub.add_parser("calibration", help="Set calibration percent (0-100) or status")
  s.add_argument("value")
  s.set_defaults(fn=cmd_calibration)

  s = sub.add_parser("gps", help="Set GPS coordinates, track, mode track|fixed, fix on/off, or drive on/off")
  s.add_argument("lat")
  s.add_argument("lon", nargs="?")
  s.add_argument("--bearing")
  s.add_argument("--alt")
  s.add_argument("--accuracy")
  s.set_defaults(fn=cmd_gps)

  s = sub.add_parser("camera", help="Control fake camera video/pattern/brightness/drop")
  s.add_argument("action", choices=["video", "pattern", "black", "frozen", "brightness", "drop"])
  s.add_argument("value", nargs="?")
  s.set_defaults(fn=cmd_camera)

  s = sub.add_parser("mic", help="Set fake ambient sound level in dB")
  s.add_argument("db")
  s.set_defaults(fn=cmd_mic)

  s = sub.add_parser("leds", help="Show current LED state and recent log")
  s.add_argument("--tail", type=int, default=15)
  s.set_defaults(fn=cmd_leds)

  s = sub.add_parser("speaker", help="Show last speaker event and recent log")
  s.add_argument("--tail", type=int, default=15)
  s.set_defaults(fn=cmd_speaker)

  s = sub.add_parser("button", help="Simulate physical button (hold=pair/confirm, confirm=approve code, press=short press, status=show code)")
  s.add_argument("action", choices=["press", "hold", "confirm", "status"])
  s.set_defaults(fn=lambda a: _run_button(a.action))

  s = sub.add_parser("setup", help="Mark openpilot onboarding complete or reset it")
  s.add_argument("action", choices=["complete", "reset"])
  s.set_defaults(fn=cmd_setup)

  s = sub.add_parser("set", help="Set any raw section.key to a JSON value")
  s.add_argument("key")
  s.add_argument("value")
  s.set_defaults(fn=cmd_set)

  return p


def main() -> int:
  args = build_parser().parse_args()
  return int(args.fn(args) or 0)


if __name__ == "__main__":
  raise SystemExit(main())
