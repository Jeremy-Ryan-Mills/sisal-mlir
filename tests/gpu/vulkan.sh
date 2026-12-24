#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cmake -S runtime/vulkan -B build/vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build/vulkan --parallel 2
for name in relu scale_bias_relu saxpy leaky_relu; do
    build/compiler/sisalc -O1 --emit-spirv "examples/$name.sis" > "$work/$name.spv"
    spirv-val --target-env vulkan1.1 "$work/$name.spv"
done
build/vulkan/sisal-vulkan-test "$work/relu.spv" "$work/scale_bias_relu.spv" \
    "$work/saxpy.spv" "$work/leaky_relu.spv"
