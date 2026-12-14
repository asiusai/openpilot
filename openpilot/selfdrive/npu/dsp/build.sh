#!/usr/bin/env bash
# build.sh [SOURCE.c OUT.dsp]: build the DSP program. Needs clang 18 with the Hexagon target, lld, and the headers of the Hexagon SDK (HEXAGON_SDK).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source=${1:-model.c}; out=$(realpath -m "${2:-$here/model.dsp}")
# The Hexagon compiler orders instructions by memory address, and the paths and the environment change the addresses.
# For the same bytes on every PC: fixed addresses, one fixed folder, and an empty environment. One build at a time.
work=/tmp/npu-dsp-build; rm -rf "$work"; mkdir -p "$work"; cp -r "$here" "$work/dsp"; ln -s "${HEXAGON_SDK:?}" "$work/sdk"
cd "$work/dsp"
env -i PATH=/usr/bin:/bin setarch -R "${CC:-clang-18}" --target=hexagon -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -O3 -fno-builtin -ffreestanding \
  -fno-stack-protector -fPIC -Wall -Wno-unused-function -Iinclude -I../sdk/incs -I../sdk/incs/stddef -c "$source" -o ../model.o
env -i PATH=/usr/bin:/bin "${LLD:-ld.lld-18}" -shared --hash-style=sysv -T dsp.ld ../model.o -o "$out"
rm -rf "$work"
