## Neural networks in openpilot
To view the architecture of the ONNX networks, you can use [netron](https://netron.app/)

## Hexagon DSP (NPU)
On an Asius Dragon, the param `DragonDrivingBackend` selects the driving model for the next drive:

| Value | Driving model | Driver monitoring |
| --- | --- | --- |
| `NPU` (default) | The small model on the DSP | DSP |
| `GPU` | The small model on the GPU | GPU |
| `BIG_NPU` | The big model on the DSP | DSP |

The NPU model files are not in Git. [`driving_npu/models.json`](driving_npu/models.json) has the address and the SHA-256 of each one
on [Hugging Face](https://huggingface.co/karelnagel/openpilot-npu), and the SHA-256 of the model file that it was made from.
`hexagond` downloads the files for the selected backend to `/data/npu_models`, and the updater gets the files of a new version before it installs it.
Until the small models are there, the GPU runs both models. Until the big model is there, `BIG_NPU` drives with the small model on the DSP.

A new model file needs a new conversion on a PC: [small models](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon#a-new-model),
[big driving model](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon/big#a-new-model).
The build on a Dragon stops when `models.json` does not belong to the ONNX files.

`fastrpc_shell_unsigned_3` starts each DSP process. It is Qualcomm's file for the Radxa Dragon Q6A (`CDSP.HT.2.5.c4-00004-KODIAK-1`)
from [hexagon-dsp-binaries](https://github.com/linux-msm/hexagon-dsp-binaries), without changes. It has [its own license](driving_npu/fastrpc_shell_unsigned_3.LICENSE.txt), not the openpilot license.
