#pragma once

#include "IR.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include <string_view>

namespace sisal {
// Build verified-type frontend IR into the SISAL dialect, preserving source
// locations.
mlir::OwningOpRef<mlir::ModuleOp>
emit(const std::vector<ir::Function> &functions, mlir::MLIRContext &context,
     std::string_view path, std::string_view source);
} // namespace sisal
