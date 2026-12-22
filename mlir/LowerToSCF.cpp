#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <limits>

using namespace mlir;

Value sisal::allocateArray(OpBuilder &builder, Location loc, MemRefType type,
                           Value length) {
  Value array = builder.create<memref::AllocOp>(loc, type, ValueRange{length});
  // malloc(0) may return null. Only nonempty arrays require storage.
  Value address =
      builder.create<memref::ExtractAlignedPointerAsIndexOp>(loc, array);
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value allocated = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                                  address, zero);
  Value empty = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              length, zero);
  Value ok = builder.create<arith::OrIOp>(loc, allocated, empty);
  builder.create<cf::AssertOp>(loc, ok, "array allocation failed");
  return array;
}

namespace {
struct Bounds {
  Value lower, end, step;
};

Bounds widenBounds(OpBuilder &b, Location loc, Value lower, Value upper) {
  // i32::MAX + 1 must be representable as SCF's exclusive upper bound.
  Value lo = b.create<arith::ExtSIOp>(loc, b.getI64Type(), lower);
  Value hi = b.create<arith::ExtSIOp>(loc, b.getI64Type(), upper);
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  return {lo, b.create<arith::AddIOp>(loc, hi, one), one};
}

Value inlineTerm(IRRewriter &rewriter, OpBuilder &b, Location loc, Block &body,
                 Value iv) {
  auto yield = cast<sisal::YieldOp>(body.getTerminator());
  Value index = b.create<arith::TruncIOp>(loc, b.getI32Type(), iv);
  rewriter.inlineBlockBefore(&body, b.getInsertionBlock(),
                             b.getInsertionPoint(), index);
  Value term = yield.getValue();
  rewriter.eraseOp(yield);
  return term;
}

Value checkedAdd(OpBuilder &b, Location loc, Value lhs, Value rhs) {
  Value wideLhs = b.create<arith::ExtSIOp>(loc, b.getI64Type(), lhs);
  Value wideRhs = b.create<arith::ExtSIOp>(loc, b.getI64Type(), rhs);
  Value wide = b.create<arith::AddIOp>(loc, wideLhs, wideRhs);
  Value sum = b.create<arith::TruncIOp>(loc, b.getI32Type(), wide);
  Value check = b.create<arith::ExtSIOp>(loc, b.getI64Type(), sum);
  Value fits =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, wide, check);
  b.create<cf::AssertOp>(loc, fits, "integer overflow");
  return sum;
}

Value reductionIdentity(OpBuilder &builder, Operation *op) {
  auto loc = op->getLoc();
  Type type = op->getResult(0).getType();
  if (isa<sisal::OrderedSumOp>(op))
    return builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(type));
  bool greatest = isa<sisal::OrderedGreatestOp>(op);
  if (type.isF32()) {
    auto infinity =
        llvm::APFloat::getInf(llvm::APFloat::IEEEsingle(), greatest);
    return builder.create<arith::ConstantFloatOp>(loc, infinity,
                                                  builder.getF32Type());
  }
  int32_t limit = greatest ? std::numeric_limits<int32_t>::min()
                           : std::numeric_limits<int32_t>::max();
  return builder.create<arith::ConstantIntOp>(loc, limit, 32);
}

Value extremum(OpBuilder &builder, Location loc, Operation *op, Value current,
               Value term) {
  if (isa<sisal::OrderedGreatestOp>(op)) {
    if (term.getType().isF32())
      return builder.create<arith::MaximumFOp>(loc, current, term);
    return builder.create<arith::MaxSIOp>(loc, current, term);
  }
  if (term.getType().isF32())
    return builder.create<arith::MinimumFOp>(loc, current, term);
  return builder.create<arith::MinSIOp>(loc, current, term);
}

template <typename Reduction>
void lowerReduction(IRRewriter &rewriter, Reduction op) {
  Location loc = op.getLoc();
  Bounds bounds = widenBounds(rewriter, loc, op.getLower(), op.getUpper());
  Value initial = reductionIdentity(rewriter, op);
  auto loop = rewriter.create<scf::ForOp>(
      loc, bounds.lower, bounds.end, bounds.step, ValueRange{initial},
      [&](OpBuilder &b, Location loc, Value iv, ValueRange args) {
        Value term = inlineTerm(rewriter, b, loc, op.getBody().front(), iv);
        Value next;
        if (!isa<sisal::OrderedSumOp>(op.getOperation())) {
          next = extremum(b, loc, op, args.front(), term);
        } else if (term.getType().isF32()) {
          // Starting the fold with the first term preserves singleton -0.0.
          Value sum = b.create<arith::AddFOp>(loc, args.front(), term);
          Value first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                iv, bounds.lower);
          next = b.create<arith::SelectOp>(loc, first, term, sum);
        } else {
          next = checkedAdd(b, loc, args.front(), term);
        }
        b.create<scf::YieldOp>(loc, next);
      });
  rewriter.replaceOp(op, loop.getResults());
}

void lowerArrayOf(IRRewriter &rewriter, sisal::ArrayOfOp op) {
  Location loc = op.getLoc();
  Bounds bounds = widenBounds(rewriter, loc, op.getLower(), op.getUpper());
  Value nonempty = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::slt, bounds.lower, bounds.end);
  Value span = rewriter.create<arith::SubIOp>(loc, bounds.end, bounds.lower);
  Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 64);
  Value count = rewriter.create<arith::SelectOp>(loc, nonempty, span, zero);
  Value size =
      rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), count);
  Value one = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
  Value origin =
      rewriter.create<arith::SelectOp>(loc, nonempty, op.getLower(), one);

  Value array =
      sisal::allocateArray(rewriter, loc, op.getArray().getType(), size);

  rewriter.create<scf::ForOp>(
      loc, bounds.lower, bounds.end, bounds.step, ValueRange{},
      [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
        Value term = inlineTerm(rewriter, b, loc, op.getBody().front(), iv);
        Value offset = b.create<arith::SubIOp>(loc, iv, bounds.lower);
        Value pos = b.create<arith::IndexCastOp>(loc, b.getIndexType(), offset);
        b.create<memref::StoreOp>(loc, term, array, ValueRange{pos});
        b.create<scf::YieldOp>(loc);
      });
  rewriter.replaceOp(op, {array, origin});
}

void lowerLoad(IRRewriter &rewriter, sisal::LoadOp op) {
  Location loc = op.getLoc();
  Value index = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                op.getIndex());
  Value lower = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                op.getOrigin());
  Value offset = rewriter.create<arith::SubIOp>(loc, index, lower);
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value size = rewriter.create<memref::DimOp>(loc, op.getArray(), zero);
  Value length =
      rewriter.create<arith::IndexCastUIOp>(loc, rewriter.getI64Type(), size);
  // Unsigned comparison rejects negative offsets as well.
  Value valid = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                               offset, length);
  rewriter.create<cf::AssertOp>(loc, valid, "array index out of bounds");
  Value pos =
      rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), offset);
  rewriter.replaceOpWithNewOp<memref::LoadOp>(op, op.getArray(),
                                              ValueRange{pos});
}

struct LowerToSCFPass : PassWrapper<LowerToSCFPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToSCFPass)

  StringRef getArgument() const final { return "lower-sisal-to-scf"; }
  StringRef getDescription() const final {
    return "Lower SISAL ranges to ordered CPU loops";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    IRRewriter rewriter(&getContext());
    // Lower inner loops before transferring their containing block to SCF.
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (auto array = dyn_cast<sisal::ArrayOfOp>(op)) {
        rewriter.setInsertionPoint(op);
        lowerArrayOf(rewriter, array);
      } else if (auto load = dyn_cast<sisal::LoadOp>(op)) {
        rewriter.setInsertionPoint(op);
        lowerLoad(rewriter, load);
      } else if (auto sum = dyn_cast<sisal::OrderedSumOp>(op)) {
        rewriter.setInsertionPoint(op);
        lowerReduction(rewriter, sum);
      } else if (auto greatest = dyn_cast<sisal::OrderedGreatestOp>(op)) {
        rewriter.setInsertionPoint(op);
        lowerReduction(rewriter, greatest);
      } else if (auto least = dyn_cast<sisal::OrderedLeastOp>(op)) {
        rewriter.setInsertionPoint(op);
        lowerReduction(rewriter, least);
      }
    });
  }
};
} // namespace

std::unique_ptr<mlir::Pass> sisal::createLowerToSCFPass() {
  return std::make_unique<LowerToSCFPass>();
}

void sisal::registerLowerToSCFPass() { PassRegistration<LowerToSCFPass>(); }
