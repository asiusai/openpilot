## Neural networks in openpilot
To view the architecture of the ONNX networks, you can use [netron](https://netron.app/)

## Hexagon DSP (NPU)
On an Asius Dragon, the param `DragonDrivingBackend` selects the driving model for the next drive:

| Value | Driving model | Driver monitoring |
| --- | --- | --- |
| `NPU` (default) | The small model on the DSP | DSP |
| `GPU` | The small model on the GPU | GPU |
| `BIG_NPU` | The big model on the DSP | DSP |

| File in `driving_npu` | Use |
| --- | --- |
| `driving-calibration.npz`, `monitoring-calibration.npz` | The build uses them to convert `driving_supercombo.onnx` and `dmonitoring_model.onnx` |
| `big.json` | Address and hash of the big driving model with 8-bit weights, made from `big_driving_tinygrad.pkl` |

The big model is too large for Git. With `BIG_NPU`, `hexagond` downloads it to `/data/npu_models`, and the updater gets it with each update.
Until the download is complete, `BIG_NPU` drives with the small model on the DSP.

A new model file needs a new conversion: [small models](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon#a-new-model),
[big driving model](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon/big#a-new-model).

`fastrpc_shell_unsigned_3` starts each DSP process. It is Qualcomm's file for the Radxa Dragon Q6A (`CDSP.HT.2.5.c4-00004-KODIAK-1`)
from [hexagon-dsp-binaries](https://github.com/linux-msm/hexagon-dsp-binaries), without changes. It has [its own license](driving_npu/fastrpc_shell_unsigned_3.LICENSE.txt), not the openpilot license.
