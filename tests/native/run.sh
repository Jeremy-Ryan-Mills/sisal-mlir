#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ulimit -c 0

llvm_prefix=$(llvm-config --prefix)
cmake -S . -B build/compiler -DMLIR_DIR="$llvm_prefix/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build build/compiler --parallel 2
ctest --test-dir build/compiler --output-on-failure

build/compiler/mlir/sisal-opt --split-input-file --verify-diagnostics tests/mlir/ranges.mlir -o /dev/null
build/compiler/mlir/sisal-opt --lower-sisal-to-scf tests/mlir/empty-origin.mlir -o "$work/origin.mlir"
mlir-opt --canonicalize "$work/origin.mlir" -o "$work/origin-folded.mlir"
FileCheck tests/mlir/empty-origin.mlir --input-file="$work/origin-folded.mlir"
build/compiler/mlir/sisal-opt --fuse-sisal-array-reduction tests/mlir/fusion.mlir -o "$work/fused.mlir"
FileCheck tests/mlir/fusion.mlir --input-file="$work/fused.mlir"
build/compiler/mlir/sisal-opt --fuse-sisal-array-maps tests/mlir/fusion.mlir -o "$work/maps.mlir"
FileCheck tests/mlir/fusion.mlir --check-prefix=MAP --input-file="$work/maps.mlir"
build/compiler/mlir/sisal-opt --lower-sisal-to-scf=hoist-bounds tests/mlir/fusion.mlir -o "$work/bounds.mlir"
FileCheck tests/mlir/fusion.mlir --check-prefix=BOUNDS --input-file="$work/bounds.mlir"
build/compiler/mlir/sisal-opt --lower-sisal-to-scf=parallel tests/mlir/parallel.mlir -o "$work/parallel.mlir"
FileCheck tests/mlir/parallel.mlir --input-file="$work/parallel.mlir"
mlir-opt --gpu-map-parallel-loops --convert-parallel-loops-to-gpu --gpu-kernel-outlining \
    "$work/parallel.mlir" -o "$work/gpu.mlir"
FileCheck tests/mlir/parallel.mlir --check-prefix=GPU --input-file="$work/gpu.mlir"

# A percent sign in the source path must be printed literally in diagnostics.
cat examples/dot_product.sis examples/squared_distance.sis examples/squared_distance_helpers.sis \
    examples/relu.sis examples/scale_bias_relu.sis examples/softmax.sis tests/native/cases.sis > "$work/cases%s.sis"
cat tests/native/conditionals.sis examples/relu_sum.sis examples/relu_array_sum.sis > "$work/conditionals.sis"
build/compiler/sisalc --emit-header "$work/cases%s.sis" > "$work/cases.h"
build/compiler/sisalc --emit-header tests/native/calls.sis > "$work/calls.h"
build/compiler/sisalc --emit-header "$work/conditionals.sis" > "$work/conditionals.h"
build/compiler/sisalc --emit-header examples/squared_distance.sis > "$work/squared-distance.h"
test_native() {
    build/compiler/sisalc "$@" --emit-obj "$work/cases%s.sis" > "$work/cases.o"
    build/compiler/sisalc "$@" --emit-obj tests/native/calls.sis > "$work/calls.o"
    build/compiler/sisalc "$@" --emit-obj "$work/conditionals.sis" > "$work/conditionals.o"
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Wpedantic -Werror -I "$work" tests/native/host.cpp "$work/cases.o" "$work/calls.o" "$work/conditionals.o" -lm -o "$work/host"
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I "$work" tests/native/c_api.c "$work/cases.o" "$work/calls.o" "$work/conditionals.o" -lm -o "$work/c-host"
    "$work/c-host"
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I "$work" examples/squared_distance.c "$work/cases.o" -lm -o "$work/example"
    test "$("$work/example")" = "Squared distance: 25.0"
    (
        # Metadata extraction must use bounded stack space even for large ranges.
        ulimit -s 1024
        "$work/host"
        # Limit the trap subprocesses to 256 MiB so the full i32 range allocation fails deterministically.
        ulimit -v 262144
        for case in below-origin past-end second-array wide-offset sum-overflow product-overflow \
            array-below array-above array-empty array-allocation fused-source-bounds \
            fusion-trap-order call-bounds call-overflow conditional-overflow \
            conditional-bounds guarded-sum-bounds factorial-overflow helper-bounds \
            inlined-trap-order negate-overflow divide-zero divide-negative-zero \
            divide-overflow scaled-sum-zero greatest-bounds fused-least-bounds returned-array-bounds \
            negative-length copy-size-overflow map-trap-order map-source-bounds softmax-bounds \
            null-descriptor null-result negative-input-length bad-offset bad-stride \
            null-base null-data unaligned-data second-ends-first sum-before-bounds divide-before-bounds; do
            status=0
            "$work/host" "$case" > "$work/trap.out" 2> "$work/trap.log" || status=$?
            # SIGABRT = 6 on Linux. A redirected diagnostic must survive abort.
            if [ "$status" -ne 134 ] || [ -s "$work/trap.out" ] ||
                ! grep -Eq '\.sis:[0-9]+:[0-9]+: runtime error: ' "$work/trap.log"; then
                cat "$work/trap.out" "$work/trap.log" >&2
                echo "$case: expected SIGABRT and a source diagnostic on stderr, got status $status" >&2
                exit 1
            fi
            case "$case" in
            below-origin)
                grep -Fx "$work/cases%s.sis:5:14: runtime error: array index out of bounds (index 1, bounds [2, 2])" "$work/trap.log" > /dev/null
                ;;
            second-array)
                grep -Fx "$work/cases%s.sis:5:21: runtime error: array index out of bounds (index 1, bounds [-2, -2])" "$work/trap.log" > /dev/null
                ;;
            second-ends-first)
                grep -Fx "$work/cases%s.sis:5:21: runtime error: array index out of bounds (index 2, bounds [1, 1])" "$work/trap.log" > /dev/null
                ;;
            past-end)
                grep -Fx "$work/cases%s.sis:5:14: runtime error: array index out of bounds (index 2, bounds [1, 1])" "$work/trap.log" > /dev/null
                ;;
            sum-before-bounds)
                grep -F "integer overflow" "$work/trap.log" > /dev/null
                ;;
            wide-offset)
                grep -F "index 1, bounds [-2147483648, -2147483648]" "$work/trap.log" > /dev/null
                ;;
            array-empty)
                grep -F "index 1, bounds [1, 0]" "$work/trap.log" > /dev/null
                ;;
            fused-least-bounds)
                grep -F "array index out of bounds (index 0, bounds [-1, -1])" "$work/trap.log" > /dev/null
                ;;
            fusion-trap-order|inlined-trap-order|greatest-bounds|returned-array-bounds|map-trap-order|map-source-bounds|softmax-bounds)
                grep -F "array index out of bounds" "$work/trap.log" > /dev/null
                ;;
            divide-zero|divide-negative-zero|scaled-sum-zero|divide-before-bounds)
                grep -F "real division by zero" "$work/trap.log" > /dev/null
                ;;
            divide-overflow)
                grep -F "real division overflow" "$work/trap.log" > /dev/null
                ;;
            negative-length|negative-input-length|copy-size-overflow)
                grep -F "invalid array length" "$work/trap.log" > /dev/null
                ;;
            null-descriptor|null-result)
                grep -F "null array descriptor or result pointer" "$work/trap.log" > /dev/null
                ;;
            bad-offset)
                grep -F "array offset must be zero" "$work/trap.log" > /dev/null
                ;;
            bad-stride)
                grep -F "array stride must be one" "$work/trap.log" > /dev/null
                ;;
            null-base|null-data|unaligned-data)
                grep -F "invalid array storage" "$work/trap.log" > /dev/null
                ;;
            esac
        done
    )
    echo "Native CPU acceptance tests passed at $*."
}

test_native -O0
test_native -O1
test_native -O0 --parallel
test_native -O1 --parallel
