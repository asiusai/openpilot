#!/usr/bin/env bash
# VamOS starts this file as /data/launch.sh (service stack) after it installs this repository to /data/openpilot.
# It runs as the VamOS owner user (vamos) inside service stack (VamOS docs/runtime.md).
set -e
cd /data/openpilot
DIR="$(pwd)"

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

if [ ! -f /ASIUS ]; then
  exec ./launch_openpilot.sh
fi

source "$DIR/launch_env.sh"

# Remove an interrupted Git index lock left by a previous boot.
[ -f "$DIR/.git/index.lock" ] && rm -f "$DIR/.git/index.lock"

# Install a finalized overlay only when the checkout has not changed since staging.
if [ -f "$DIR/.overlay_init" ]; then
  if find "$DIR/.git" -newer "$DIR/.overlay_init" -print -quit | grep -q '.' 2>/dev/null; then
    echo "$DIR has been modified, skipping overlay update installation"
  elif [ -f "$STAGING_ROOT/finalized/.overlay_consistent" ] && [ -f "$STAGING_ROOT/finalized/.install_requested" ]; then
    if [ ! -d /data/safe_staging/old_openpilot ]; then
      echo "Valid overlay update found, installing"
      LAUNCHER_LOCATION="${BASH_SOURCE[0]}"
      mv "$DIR" /data/safe_staging/old_openpilot
      mv "$STAGING_ROOT/finalized" "$DIR"
      cd "$DIR"
      rm -f .install_requested .vamos_update_pending
      if [ -f "$DIR/launch.sh" ]; then
        chmod 0755 "$DIR/launch.sh"
        if [ ! -L /data/launch.sh ] && [ -w /data/launch.sh ]; then
          cp "$DIR/launch.sh" /data/launch.sh
          chmod 0755 /data/launch.sh
        fi
      fi
      echo "Restarting launch script $LAUNCHER_LOCATION"
      exec "$LAUNCHER_LOCATION"
    else
      echo "openpilot backup found, not updating"
    fi
  fi
fi

ln -sfn "$DIR" /data/pythonpath
export PYTHONPATH="$DIR"
ln -sfn "$DIR/msgq_repo/msgq" "$DIR/msgq"
ln -sfn "$DIR/opendbc_repo/opendbc" "$DIR/opendbc"
ln -sfn "$DIR/rednose_repo/rednose" "$DIR/rednose"
ln -sfn "$DIR/teleoprtc_repo/teleoprtc" "$DIR/teleoprtc"
ln -sfn "$DIR/tinygrad_repo/tinygrad" "$DIR/tinygrad"

tmux capture-pane -pq -S-1000 > /tmp/launch_log
cd "$DIR/openpilot/system/manager"
if [ -n "${FORCE_BUILD:-}" ] || [ ! -x ./build_check ] || ! ./build_check "$DIR/.build_stamp"; then
  python3 -m openpilot.system.manager.build_stamp
fi
exec ./manager.py
