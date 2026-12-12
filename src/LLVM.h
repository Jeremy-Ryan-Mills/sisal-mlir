#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace sisal {
// Lower standard CPU MLIR and print verified LLVM IR to stdout.
// Emits diagnostics and returns failure if conversion or output fails.
mlir::LogicalResult emitLLVM(mlir::ModuleOp module);
// Write a position-independent object for the native 64-bit target to stdout.
// Emits diagnostics on failure and buffers output until code generation
// succeeds.
mlir::LogicalResult emitObject(mlir::ModuleOp module);
} // namespace sisal
