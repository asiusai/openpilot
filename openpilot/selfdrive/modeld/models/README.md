## Neural networks in openpilot
To view the architecture of the ONNX networks, you can use [netron](https://netron.app/)

## Hexagon DSP (NPU)
On an Asius Dragon, both models run on the DSP. The param `DragonDrivingBackend` selects the driving model for the next drive:
`BIG_NPU` (default) for the big model, `NPU` for the small model. A Dragon builds no tinygrad models.

The NPU model files are Git LFS files in [`driving_npu`](driving_npu): `driving.bin`, `monitoring.bin` and `big.bin`, and the calibration
files of the small models for tests. [`models.json`](driving_npu/models.json) has the SHA-256 of each model file, and the SHA-256 of the file
that it was made from. This fork keeps all its LFS files in the Hugging Face bucket [`AsiusAI/openpilot-lfs`](https://huggingface.co/buckets/AsiusAI/openpilot-lfs).

A Dragon skips the LFS files that it does not drive with: comma's GPU models and the calibration files ([`tools/lfs.sh`](../../../../tools/lfs.sh)).
The build reads the hashes of the ONNX files from their LFS pointers. The tests download a skipped file when they need it.

A new model file needs a new conversion on a PC: [small models](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon#a-new-model),
[big driving model](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon/big#a-new-model).
The build on a Dragon stops when `models.json` does not belong to the ONNX files.

`fastrpc_shell_unsigned_3` starts each DSP process. It is Qualcomm's file for the Radxa Dragon Q6A (`CDSP.HT.2.5.c4-00004-KODIAK-1`)
from [hexagon-dsp-binaries](https://github.com/linux-msm/hexagon-dsp-binaries), without changes. It has [its own license](driving_npu/fastrpc_shell_unsigned_3.LICENSE.txt), not the openpilot license.
