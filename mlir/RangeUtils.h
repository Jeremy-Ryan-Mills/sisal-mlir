#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"

namespace sisal {
inline bool sameBound(mlir::Value lhs, mlir::Value rhs) {
  if (lhs == rhs)
    return true;
  llvm::APInt left, right;
  return mlir::matchPattern(lhs, mlir::m_ConstantInt(&left)) &&
         mlir::matchPattern(rhs, mlir::m_ConstantInt(&right)) && left == right;
}

inline bool nonTrappingScalar(mlir::Operation &op) {
  using namespace mlir;
  return isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
             arith::NegFOp, arith::CmpFOp, arith::SelectOp, math::ExpOp,
             math::SqrtOp>(op);
}
} // namespace sisal
