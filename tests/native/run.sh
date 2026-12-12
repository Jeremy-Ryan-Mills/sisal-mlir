#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ulimit -c 0

cat examples/dot_product.sis examples/squared_distance.sis tests/native/cases.sis > "$work/cases.sis"
cargo run --locked --quiet -- --emit-mlir "$work/cases.sis" > "$work/cases.mlir"
mlir-opt "$work/cases.mlir" --convert-scf-to-cf --convert-arith-to-llvm \
    --finalize-memref-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
    --reconcile-unrealized-casts -o "$work/lowered.mlir"
mlir-translate --mlir-to-llvmir "$work/lowered.mlir" -o "$work/cases.ll"
llc -filetype=obj -relocation-model=pic "$work/cases.ll" -o "$work/cases.o"
rustc --edition 2024 -D warnings tests/native/host.rs -C "link-arg=$work/cases.o" -o "$work/host"

"$work/host"
# Limit the trap subprocesses to 256 MiB so the full i32 range allocation fails deterministically.
ulimit -v 262144
for case in below-origin past-end wide-offset sum-overflow product-overflow array-below array-above array-empty array-allocation; do
    status=0
    "$work/host" "$case" > "$work/trap.log" 2>&1 || status=$?
    # The LLVM lowering of cf.assert calls abort (SIGABRT = 6 on Linux).
    if [ "$status" -ne 134 ]; then
        cat "$work/trap.log" >&2
        echo "$case: expected SIGABRT, got status $status" >&2
        exit 1
    fi
done
echo "Native CPU acceptance tests passed."
