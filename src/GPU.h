#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace sisal {
// Replace a single real array map with a device kernel over prevalidated
// contiguous slices. Diagnose unsupported signatures and bodies at source.
mlir::LogicalResult lowerToGPU(mlir::ModuleOp module);
// Convert a module produced by lowerToGPU to a Vulkan compute shader.
// Write the binary to stdout only after successful conversion and
// serialization.
mlir::LogicalResult emitSPIRV(mlir::ModuleOp module);
} // namespace sisal
