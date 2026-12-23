#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace sisal {
// Replace assertions in CFG regions with native stderr diagnostics and abort.
void lowerRuntimeChecks(mlir::ModuleOp module);
} // namespace sisal
