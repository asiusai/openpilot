## Neural networks in openpilot
To view the architecture of the ONNX networks, you can use [netron](https://netron.app/)

## Hexagon DSP (NPU)
On an Asius Dragon, the driving model and the driver monitoring model run on the DSP.
`driving_npu` has one calibration file for each ONNX file. A new ONNX file needs [a new calibration](https://github.com/asiusai/tinygrad/tree/master/examples/openpilot/hexagon#a-new-model).

`fastrpc_shell_unsigned_3` starts each DSP process. It is Qualcomm's file for the Radxa Dragon Q6A (`CDSP.HT.2.5.c4-00004-KODIAK-1`)
from [hexagon-dsp-binaries](https://github.com/linux-msm/hexagon-dsp-binaries), without changes. It has [its own license](driving_npu/fastrpc_shell_unsigned_3.LICENSE.txt), not the openpilot license.
