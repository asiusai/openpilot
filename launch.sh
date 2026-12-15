#!/usr/bin/env bash
# VamOS starts this file as /data/launch.sh (service main) after it installs this repository to /data/openpilot.
set -e
cd /data/openpilot

mkdir -p /data/scons_cache /data/media/0/realdata /data/log /data/params/d /data/stats /data/safe_staging

# The Dragon has no display. hardwared enters offroad power save only when a backlight reports zero brightness.
if [ ! -d /sys/class/backlight/panel0-backlight ]; then
  sudo -n sh -c 'mount -t tmpfs tmpfs /sys/class/backlight && mkdir -p /sys/class/backlight/panel0-backlight &&
    cd /sys/class/backlight/panel0-backlight && echo 0 > bl_power && echo 255 > max_brightness && echo 0 > brightness &&
    chmod 666 bl_power brightness' || echo "launch.sh: no backlight; offroad power save is off" >&2
fi

# The first start after an install downloads the LFS files (models). Updates download them themselves.
marker=.git/vamos-lfs-head
head=$(git rev-parse HEAD)
if [ "$(cat "$marker" 2>/dev/null)" != "$head" ]; then
  until ./tools/lfs.sh pull; do
    echo "launch.sh: LFS download failed; retrying in 10 s" >&2
    sleep 10
  done
  echo "$head" > "$marker"
fi

exec ./launch_openpilot.sh
