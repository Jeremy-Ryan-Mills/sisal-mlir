#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

#include "SisalDialect.h.inc"
#define GET_OP_CLASSES
#include "SisalOps.h.inc"

namespace sisal {
void registerLowerToSCFPass();
}
