#!/usr/bin/env bash
# build.sh [OUT.dsp]: build the DSP program of the big driving model, with the driver monitoring model of ../dsp. Needs the same tools as ../dsp/build.sh.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$here/big.dsp}")
# The same fixed folder and empty environment as ../dsp/build.sh: the same bytes on every PC. One build at a time.
work=/tmp/npu-dsp-build; rm -rf "$work"; mkdir -p "$work"; cp -r "$here" "$work/big"; cp -r "$here/../dsp" "$work/dsp"; ln -s "${HEXAGON_SDK:?}" "$work/sdk"
cd "$work/big"
compile() {
  env -i PATH=/usr/bin:/bin setarch -R "${CC:-clang-18}" --target=hexagon -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -O3 -fno-builtin -ffreestanding \
    -fno-stack-protector -fPIC -Wall -Wno-unused-function -I../dsp -I../dsp/include -I../sdk/incs -I../sdk/incs/stddef "$@"
}
compile -ffp-contract=off -c big.c -o ../big.o
compile -DSHARED -c ../dsp/model.c -o ../model.o
env -i PATH=/usr/bin:/bin "${LLD:-ld.lld-18}" -shared --hash-style=sysv -T ../dsp/dsp.ld ../big.o ../model.o -o "$out"
rm -rf "$work"
