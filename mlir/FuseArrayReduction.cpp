#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;

namespace {
bool sameBound(Value lhs, Value rhs) {
  if (lhs == rhs)
    return true;
  APInt left, right;
  return matchPattern(lhs, m_ConstantInt(&left)) &&
         matchPattern(rhs, m_ConstantInt(&right)) && left == right;
}

bool scalarArithmetic(Operation &op) {
  return isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
             arith::NegFOp>(op);
}

bool supportedProducer(Operation &op) {
  // Clone the whole conditional so a checked read stays in its original arm.
  if (isa<scf::IfOp>(op))
    return llvm::all_of(op.getRegions(), [](Region &region) {
      return region.empty() || llvm::all_of(region.front().without_terminator(),
                                            supportedProducer);
    });
  return scalarArithmetic(op) ||
         isa<sisal::LoadOp, cf::AssertOp, arith::AddIOp, arith::SubIOp,
             arith::MulIOp, arith::ExtSIOp, arith::TruncIOp, arith::CmpIOp,
             arith::CmpFOp, arith::SelectOp, arith::DivFOp, arith::OrIOp,
             arith::XOrIOp>(op);
}

void fuse(IRRewriter &rewriter, sisal::OrderedSumOp consumer) {
  // An integer reduction can trap before a later producer iteration does.
  if (!consumer.getSum().getType().isF32())
    return;
  Block &body = consumer.getBody().front();
  SmallVector<sisal::LoadOp> reads;
  sisal::ArrayOfOp producer;
  for (Operation &op : body.without_terminator()) {
    if (auto load = dyn_cast<sisal::LoadOp>(op)) {
      auto array = load.getArray().getDefiningOp<sisal::ArrayOfOp>();
      if (!array || (producer && producer != array) ||
          load.getOrigin() != array.getOrigin() ||
          load.getIndex() != body.getArgument(0))
        return;
      producer = array;
      reads.push_back(load);
    } else if (!scalarArithmetic(op)) {
      return;
    }
  }
  if (!producer || producer->getBlock() != consumer->getBlock() ||
      !producer->isBeforeInBlock(consumer) ||
      !sameBound(producer.getLower(), consumer.getLower()) ||
      !sameBound(producer.getUpper(), consumer.getUpper()))
    return;

  // Moving the producer past other work could reorder a trap or memory access.
  for (Operation *op = producer->getNextNode(); op != consumer;
       op = op->getNextNode())
    if (!isa<arith::ConstantOp>(op))
      return;

  memref::DeallocOp dealloc;
  for (Operation *user : producer.getArray().getUsers()) {
    if (auto free = dyn_cast<memref::DeallocOp>(user)) {
      if (dealloc || free->getBlock() != consumer->getBlock() ||
          !consumer->isBeforeInBlock(free))
        return;
      dealloc = free;
    } else if (auto read = dyn_cast<sisal::LoadOp>(user)) {
      if (read->getBlock() != &body)
        return;
    } else {
      return;
    }
  }
  if (!dealloc)
    return;
  for (Operation *user : producer.getOrigin().getUsers())
    if (!isa<sisal::LoadOp>(user) || user->getBlock() != &body)
      return;
  Block &source = producer.getBody().front();
  if (!llvm::all_of(source.without_terminator(), supportedProducer))
    return;

  // The consumer has no trapping work. Producer checks retain their iteration
  // order, and each reduction sees exactly the original f32 term.
  rewriter.setInsertionPointToStart(&body);
  IRMapping mapping;
  mapping.map(source.getArgument(0), body.getArgument(0));
  for (Operation &op : source.without_terminator())
    rewriter.clone(op, mapping);
  Value term = mapping.lookupOrDefault(
      cast<sisal::YieldOp>(source.getTerminator()).getValue());
  for (auto read : reads)
    rewriter.replaceOp(read, term);
  rewriter.eraseOp(dealloc);
  rewriter.eraseOp(producer);
}

struct FuseArrayReductionPass
    : PassWrapper<FuseArrayReductionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseArrayReductionPass)

  StringRef getArgument() const final { return "fuse-sisal-array-reduction"; }
  StringRef getDescription() const final {
    return "Fuse array producers into ordered real reductions";
  }
  void runOnOperation() final {
    IRRewriter rewriter(&getContext());
    SmallVector<sisal::OrderedSumOp> consumers;
    getOperation().walk(
        [&](sisal::OrderedSumOp consumer) { consumers.push_back(consumer); });
    // Rewriting also erases the following deallocation, which a walk may have
    // already saved as its next operation.
    for (auto consumer : consumers)
      fuse(rewriter, consumer);
  }
};
} // namespace

std::unique_ptr<Pass> sisal::createFuseArrayReductionPass() {
  return std::make_unique<FuseArrayReductionPass>();
}

void sisal::registerFuseArrayReductionPass() {
  PassRegistration<FuseArrayReductionPass>();
}
