#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace sisal {
// Lower standard CPU MLIR and print verified LLVM IR to stdout.
// Emits diagnostics and returns failure if conversion or output fails.
mlir::LogicalResult emitLLVM(mlir::ModuleOp module);
} // namespace sisal
