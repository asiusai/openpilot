#!/usr/bin/env bash
set -e

# Runs this checkout's LFS client. Setup, updates, and branch switches run the
# copy in the checkout they switch to.
cd "$(dirname "$0")/.."

# Asius: a Dragon skips the LFS files that it does not drive with: comma's GPU models, comma's updater, and the calibration
# files of the NPU models. lfs.py reads this setting; tests get a skipped file with npu_models.lfs_file().
if [ -f /ASIUS ]; then
  M=openpilot/selfdrive/modeld/models
  git config --local lfs.fetchexclude "$M/big_driving_tinygrad.pkl,$M/big_driving_warp_*,$M/driving_supercombo.onnx,$M/dmonitoring_model.onnx,$M/driving_npu/*_calibration.npz,openpilot/common/hardware/comma/updater"
fi
exec ./lfs.py "$@"
