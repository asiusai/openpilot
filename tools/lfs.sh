#!/usr/bin/env bash
set -e

# Runs this checkout's LFS client. Setup, updates, and branch switches run the
# copy in the checkout they switch to.
cd "$(dirname "$0")/.."

# Asius: each device skips the LFS files of the other device. A Dragon (/ASIUS) runs its models on the NPU: it skips comma's model files,
# comma's updater and the calibration files of the NPU models. A comma device (/AGNOS) skips the NPU models. A PC gets all files.
# LFS_DEVICE=asius|comma|pc selects it for a checkout made elsewhere, for example a factory image. lfs.py reads lfs.fetchexclude.
device=${LFS_DEVICE:-$(if [ -f /ASIUS ]; then echo asius; elif [ -f /AGNOS ]; then echo comma; else echo pc; fi)}
M=openpilot/selfdrive/modeld/models
A=openpilot/selfdrive/assets
case $device in
  asius) git config --local lfs.fetchexclude "$M/*.onnx,$M/big_driving_*,openpilot/common/hardware/comma/updater,openpilot/selfdrive/npu/models/*_calibration.npz,$A/training,$A/fonts,$A/emoji.npz,$A/icons,$A/icons_mici,$A/body,$A/images,openpilot/selfdrive/ui/installer,docs/assets" ;;
  comma) git config --local lfs.fetchexclude "openpilot/selfdrive/npu/models" ;;
  pc) ;;
  *) echo "LFS_DEVICE must be asius, comma or pc" >&2; exit 1 ;;
esac
exec ./lfs.py "$@"
