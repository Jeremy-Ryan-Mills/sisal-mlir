#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace sisal {
// Replace a single real array map with a device kernel over prevalidated
// contiguous slices. Diagnose unsupported signatures and bodies at source.
mlir::LogicalResult lowerToGPU(mlir::ModuleOp module);
} // namespace sisal
