#!/usr/bin/env bash
# VamOS starts this file as /data/launch.sh (service stack) after it installs this repository to /data/openpilot.
# It runs as the VamOS owner user (vamos) inside service stack (VamOS docs/runtime.md).
set -e
cd /data/openpilot

mkdir -p /data/scons_cache /data/media/0/realdata /data/log /data/params/d /data/stats /data/safe_staging

# The first start after an install downloads the LFS files (models). Updates download them themselves.
# Skip while a finalized OTA update is waiting to swap in so .git mtime stays older than .overlay_init.
if [ ! -f /data/safe_staging/finalized/.overlay_consistent ] || [ ! -f /data/safe_staging/finalized/.install_requested ]; then
  marker=.git/vamos-lfs-head
  head=$(git rev-parse HEAD)
  if [ "$(cat "$marker" 2>/dev/null)" != "$head" ]; then
    until ./tools/lfs.sh pull; do
      echo "launch.sh: LFS download failed; retrying in 10 s" >&2
      sleep 10
    done
    echo "$head" > "$marker"
  fi
fi

exec ./launch_openpilot.sh
