#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

for name in relu scale_bias_relu leaky_relu; do
    build/compiler/sisalc -O1 --emit-spirv "examples/$name.sis" > "$work/$name.spv"
    spirv-val --target-env vulkan1.1 "$work/$name.spv"
done

spirv-dis "$work/scale_bias_relu.spv" -o "$work/map.asm"
FileCheck "$0" --input-file="$work/map.asm"
# CHECK: OpEntryPoint GLCompute %sisal_scale_bias_relu "sisal_scale_bias_relu"
# CHECK: OpExecutionMode %sisal_scale_bias_relu LocalSize 128 1 1
# CHECK: %[[SOURCE:[0-9]+]] = OpString "examples/scale_bias_relu.sis"
# CHECK: OpDecorate %[[PRODUCT:[0-9]+]] NoContraction
# CHECK: OpDecorate %[[SUM:[0-9]+]] NoContraction
# CHECK: OpDecorate %sisal_scale_bias_relu_arg_0 Binding 0
# CHECK: OpDecorate %sisal_scale_bias_relu_arg_1 Binding 1
# CHECK: OpDecorate %sisal_scale_bias_relu_arg_2 Binding 2
# CHECK: %[[ACTIVE:[0-9]+]] = OpULessThan
# CHECK: OpBranchConditional %[[ACTIVE]]
# CHECK: OpLine %[[SOURCE]] 5 45
# CHECK: %[[PRODUCT]] = OpFMul
# CHECK: %[[SUM]] = OpFAdd %float %[[PRODUCT]]
# CHECK: OpStore

spirv-dis "$work/leaky_relu.spv" -o "$work/leaky.asm"
FileCheck "$0" --check-prefix=LEAKY --input-file="$work/leaky.asm"
# LEAKY: OpDecorate %[[SCALED:[0-9]+]] NoContraction
# LEAKY: %[[NEGATIVE:[0-9]+]] = OpFOrdLessThan
# LEAKY: OpBranchConditional %[[NEGATIVE]] %[[THEN:[0-9]+]] %[[ELSE:[0-9]+]]
# LEAKY: %[[THEN]] = OpLabel
# LEAKY: %[[SCALED]] = OpFMul
# LEAKY: %[[ELSE]] = OpLabel

build/compiler/sisalc --emit-spirv - > "$work/math.spv" <<'SISAL'
function f(a,b: array[real]; lo,hi: integer returns array[real])
    for i in lo,hi returns array of sqrt(exp(a[i] - b[i])) end for
end function
SISAL
spirv-val --target-env vulkan1.1 "$work/math.spv"
spirv-dis "$work/math.spv" -o "$work/math.asm"
FileCheck "$0" --check-prefix=MATH --input-file="$work/math.asm"
# MATH: OpDecorate %[[DIFF:[0-9]+]] NoContraction
# MATH: OpDecorate %sisal_f_arg_3 Binding 3
# MATH: %[[DIFF]] = OpFSub
# MATH: OpExtInst {{.*}} Exp %[[DIFF]]
# MATH: OpExtInst {{.*}} Sqrt
