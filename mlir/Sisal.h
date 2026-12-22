#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Pass/Pass.h"

#include "SisalDialect.h.inc"
#define GET_OP_CLASSES
#include "SisalOps.h.inc"

namespace sisal {
// Allocate a dynamic rank-one array. Only an empty array may have null storage.
mlir::Value allocateArray(mlir::OpBuilder &builder, mlir::Location loc,
                          mlir::MemRefType type, mlir::Value length);

// Construct the ordered CPU lowering pass for an in-process pipeline.
std::unique_ptr<mlir::Pass> createLowerToSCFPass();
void registerLowerToSCFPass();
// Fuse eligible producer chains before considering their final reduction.
std::unique_ptr<mlir::Pass> createFuseArrayMapsPass();
void registerFuseArrayMapsPass();
// Fuse eligible array producers into ordered real reductions.
std::unique_ptr<mlir::Pass> createFuseArrayReductionPass();
void registerFuseArrayReductionPass();
} // namespace sisal
