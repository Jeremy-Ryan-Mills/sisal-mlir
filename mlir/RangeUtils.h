#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"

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
  // Keep the conditional intact. Neither arm may contain a guarded load or
  // a check that could fail before another iteration finishes.
  if (isa<scf::IfOp>(op))
    return llvm::all_of(op.getRegions(), [](Region &region) {
      return region.empty() || llvm::all_of(region.front().without_terminator(),
                                            nonTrappingScalar);
    });
  return isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
             arith::NegFOp, arith::CmpFOp, arith::SelectOp, math::ExpOp,
             math::SqrtOp>(op);
}
} // namespace sisal
