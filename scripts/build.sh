#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES="${GPU_ARCH:-gfx1201}"
cmake --build build -j
