#include "RangeUtils.h"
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

Value arrayLength(OpBuilder &b, sisal::LoadOp load) {
  Location loc = load.getLoc();
  Value size = b.create<memref::DimOp>(loc, load.getArray(), 0);
  return b.create<arith::IndexCastUIOp>(loc, b.getI64Type(), size);
}

void checkOffset(OpBuilder &b, Location loc, Value offset, Value length) {
  // The unsigned comparison also rejects negative offsets.
  Value valid =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, offset, length);
  b.create<cf::AssertOp>(loc, valid, "array index out of bounds");
}

enum class Access { Checked, Proven };

void lowerLoad(IRRewriter &rewriter, sisal::LoadOp op, Access access) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  Location loc = op.getLoc();
  Value index = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                op.getIndex());
  Value origin = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                 op.getOrigin());
  Value offset = rewriter.create<arith::SubIOp>(loc, index, origin);
  if (access == Access::Checked)
    checkOffset(rewriter, loc, offset, arrayLength(rewriter, op));
  Value pos =
      rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), offset);
  rewriter.replaceOpWithNewOp<memref::LoadOp>(op, op.getArray(),
                                              ValueRange{pos});
}

void checkInputRanges(IRRewriter &rewriter, Bounds bounds,
                      ArrayRef<sisal::LoadOp> loads) {
  // An input either fails at the first iteration or at its exclusive end.
  // Capping at the loop end also makes empty loops skip every assertion.
  struct Input {
    Location loc;
    Value origin, length;
  };
  SmallVector<Input> inputs;
  Value firstInvalid = bounds.end;
  for (auto load : loads) {
    Location loc = load.getLoc();
    Value origin = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                   load.getOrigin());
    Value length = arrayLength(rewriter, load);
    inputs.push_back({loc, origin, length});
    Value offset = rewriter.create<arith::SubIOp>(loc, bounds.lower, origin);
    Value startsInside = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ult, offset, length);
    Value end = rewriter.create<arith::AddIOp>(loc, origin, length);
    Value failure =
        rewriter.create<arith::SelectOp>(loc, startsInside, end, bounds.lower);
    firstInvalid = rewriter.create<arith::MinSIOp>(loc, firstInvalid, failure);
  }

  // Replay checks in source order only at the first failing index. Checking
  // each array's entire range in turn could report the wrong read.
  Location loc = inputs.front().loc;
  Value failed = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                firstInvalid, bounds.end);
  rewriter.create<scf::IfOp>(loc, failed, [&](OpBuilder &b, Location loc) {
    for (const auto &input : inputs) {
      Value offset =
          b.create<arith::SubIOp>(input.loc, firstInvalid, input.origin);
      checkOffset(b, input.loc, offset, input.length);
    }
    b.create<scf::YieldOp>(loc);
  });
}

bool independentScalar(Operation &op) {
  // Scalar branches are safe, but a guarded read must stay inside its arm.
  if (isa<scf::IfOp>(op))
    return llvm::all_of(op.getRegions(), [](Region &region) {
      return region.empty() || llvm::all_of(region.front().without_terminator(),
                                            independentScalar);
    });
  return sisal::nonTrappingScalar(op);
}

// Return true only if the body contains pure scalar work and proven reads.
template <typename Range>
bool prepareLoads(IRRewriter &rewriter, Range op, Bounds bounds) {
  Block &body = op.getBody().front();
  SmallVector<sisal::LoadOp> proven, inputs;
  // A checked integer sum can overflow before a later out-of-bounds read.
  bool canHoist = !isa<sisal::OrderedSumOp>(op.getOperation()) ||
                  op->getResult(0).getType().isF32();
  for (Operation &inst : body.without_terminator()) {
    auto load = dyn_cast<sisal::LoadOp>(inst);
    if (!load) {
      canHoist &= independentScalar(inst);
      continue;
    }
    if (load.getIndex() != body.getArgument(0) ||
        load.getOrigin().getParentBlock() == &body ||
        load.getArray().getParentBlock() == &body) {
      canHoist = false;
      continue;
    }
    auto producer = load.getArray().getDefiningOp<sisal::ArrayOfOp>();
    if (producer && load.getOrigin() == producer.getOrigin() &&
        sisal::sameBound(op.getLower(), producer.getLower()) &&
        sisal::sameBound(op.getUpper(), producer.getUpper()))
      proven.push_back(load);
    else
      inputs.push_back(load);
  }
  if (canHoist && !inputs.empty()) {
    checkInputRanges(rewriter, bounds, inputs);
    proven.append(inputs);
  }
  for (auto load : proven)
    lowerLoad(rewriter, load, Access::Proven);
  return canHoist;
}

template <typename Reduction>
void lowerReduction(IRRewriter &rewriter, Reduction op, bool hoistBounds) {
  Location loc = op.getLoc();
  Bounds bounds = widenBounds(rewriter, loc, op.getLower(), op.getUpper());
  if (hoistBounds)
    prepareLoads(rewriter, op, bounds);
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

void lowerParallelMap(IRRewriter &rewriter, sisal::ArrayOfOp op, Value lower,
                      Value size, Value array) {
  Location loc = op.getLoc();
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  // Each iteration owns one position in a fresh result. Reconstruct the
  // logical index in i64 so negative origins and the full i32 range work.
  rewriter.create<scf::ParallelOp>(
      loc, ValueRange{zero}, ValueRange{size}, ValueRange{one},
      [&](OpBuilder &b, Location loc, ValueRange positions) {
        Value pos = positions.front();
        Value offset = b.create<arith::IndexCastOp>(loc, b.getI64Type(), pos);
        Value iv = b.create<arith::AddIOp>(loc, lower, offset);
        Value term = inlineTerm(rewriter, b, loc, op.getBody().front(), iv);
        b.create<memref::StoreOp>(loc, term, array, ValueRange{pos});
        b.create<scf::ReduceOp>(loc);
      });
}

void lowerArrayOf(IRRewriter &rewriter, sisal::ArrayOfOp op, bool hoistBounds,
                  bool parallel) {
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
  bool independent = false;
  if (hoistBounds || parallel)
    independent = prepareLoads(rewriter, op, bounds);
  if (parallel && independent) {
    lowerParallelMap(rewriter, op, bounds.lower, size, array);
  } else {
    rewriter.create<scf::ForOp>(
        loc, bounds.lower, bounds.end, bounds.step, ValueRange{},
        [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
          Value term = inlineTerm(rewriter, b, loc, op.getBody().front(), iv);
          Value offset = b.create<arith::SubIOp>(loc, iv, bounds.lower);
          Value pos =
              b.create<arith::IndexCastOp>(loc, b.getIndexType(), offset);
          b.create<memref::StoreOp>(loc, term, array, ValueRange{pos});
          b.create<scf::YieldOp>(loc);
        });
  }
  rewriter.replaceOp(op, {array, origin});
}

struct LowerToSCFPass : PassWrapper<LowerToSCFPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToSCFPass)

  LowerToSCFPass() = default;
  LowerToSCFPass(const LowerToSCFPass &other) : PassWrapper(other) {}
  Option<bool> hoistBounds{
      *this, "hoist-bounds",
      llvm::cl::desc("Prove or hoist direct range checks")};
  Option<bool> parallel{
      *this, "parallel",
      llvm::cl::desc("Emit scf.parallel for independent array maps")};

  StringRef getArgument() const final { return "lower-sisal-to-scf"; }
  StringRef getDescription() const final {
    return "Lower SISAL ranges to structured loops";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    IRRewriter rewriter(&getContext());
    // Lower consumers while their producers still expose the original ranges,
    // and inner loops before transferring their containing block to SCF.
    SmallVector<Operation *> ranges;
    getOperation().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<sisal::ArrayOfOp, sisal::OrderedSumOp, sisal::OrderedGreatestOp,
              sisal::OrderedLeastOp>(op))
        ranges.push_back(op);
    });
    for (Operation *op : llvm::reverse(ranges)) {
      rewriter.setInsertionPoint(op);
      if (auto array = dyn_cast<sisal::ArrayOfOp>(op))
        lowerArrayOf(rewriter, array, hoistBounds, parallel);
      else if (auto sum = dyn_cast<sisal::OrderedSumOp>(op))
        lowerReduction(rewriter, sum, hoistBounds);
      else if (auto greatest = dyn_cast<sisal::OrderedGreatestOp>(op))
        lowerReduction(rewriter, greatest, hoistBounds);
      else
        lowerReduction(rewriter, cast<sisal::OrderedLeastOp>(op), hoistBounds);
    }
    getOperation().walk([&](sisal::LoadOp load) {
      lowerLoad(rewriter, load, Access::Checked);
    });
  }
};
} // namespace

std::unique_ptr<mlir::Pass> sisal::createLowerToSCFPass(bool hoistBounds,
                                                        MapLowering maps) {
  auto pass = std::make_unique<LowerToSCFPass>();
  pass->hoistBounds = hoistBounds;
  pass->parallel = maps == MapLowering::Parallel;
  return pass;
}

void sisal::registerLowerToSCFPass() { PassRegistration<LowerToSCFPass>(); }
