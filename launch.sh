#!/usr/bin/env bash
# VamOS starts this file as /data/launch.sh (service main) after it installs this repository to /data/openpilot.
# It runs as the VamOS user program: no general sudo (VamOS docs/runtime.md).
set -e
cd /data/openpilot

mkdir -p /data/scons_cache /data/media/0/realdata /data/log /data/params/d /data/stats /data/safe_staging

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
