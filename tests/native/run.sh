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

cat examples/dot_product.sis examples/squared_distance.sis examples/squared_distance_helpers.sis tests/native/cases.sis > "$work/cases.sis"
cat tests/native/conditionals.sis examples/relu_sum.sis > "$work/conditionals.sis"
for mode in -O0 -O1; do
    build/compiler/sisalc "$mode" --emit-obj "$work/cases.sis" > "$work/cases.o"
    build/compiler/sisalc "$mode" --emit-obj tests/native/calls.sis > "$work/calls.o"
    build/compiler/sisalc "$mode" --emit-obj "$work/conditionals.sis" > "$work/conditionals.o"
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Wpedantic -Werror tests/native/host.cpp "$work/cases.o" "$work/calls.o" "$work/conditionals.o" -o "$work/host"
    (
        # Metadata extraction must use bounded stack space even for large ranges.
        ulimit -s 1024
        "$work/host"
        # Limit the trap subprocesses to 256 MiB so the full i32 range allocation fails deterministically.
        ulimit -v 262144
        for case in below-origin past-end wide-offset sum-overflow product-overflow array-below array-above array-empty array-allocation fused-source-bounds fusion-trap-order call-bounds call-overflow conditional-overflow conditional-bounds factorial-overflow helper-bounds inlined-trap-order negate-overflow; do
            status=0
            "$work/host" "$case" > "$work/trap.log" 2>&1 || status=$?
            # The LLVM lowering of cf.assert calls abort (SIGABRT = 6 on Linux).
            if [ "$status" -ne 134 ]; then
                cat "$work/trap.log" >&2
                echo "$case: expected SIGABRT, got status $status" >&2
                exit 1
            fi
            if [ "$case" = "fusion-trap-order" ] || [ "$case" = "inlined-trap-order" ]; then
                grep -F "array index out of bounds" "$work/trap.log" > /dev/null
            fi
        done
    )
done
echo "Native CPU acceptance tests passed at -O0 and -O1."
