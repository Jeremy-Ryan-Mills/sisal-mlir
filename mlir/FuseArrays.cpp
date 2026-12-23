#include "RangeUtils.h"
#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;

namespace {
bool supportedProducer(Operation &op) {
  // Clone the whole conditional so a checked read stays in its original arm.
  if (isa<scf::IfOp>(op))
    return llvm::all_of(op.getRegions(), [](Region &region) {
      return region.empty() || llvm::all_of(region.front().without_terminator(),
                                            supportedProducer);
    });
  return sisal::nonTrappingScalar(op) ||
         isa<sisal::LoadOp, cf::AssertOp, arith::AddIOp, arith::SubIOp,
             arith::MulIOp, arith::ExtSIOp, arith::TruncIOp, arith::CmpIOp,
             arith::DivFOp, arith::OrIOp, arith::XOrIOp>(op);
}

template <typename Consumer>
void fuse(IRRewriter &rewriter, Consumer consumer) {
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
    } else if (!sisal::nonTrappingScalar(op)) {
      return;
    }
  }
  if (!producer || producer->getBlock() != consumer->getBlock() ||
      !producer->isBeforeInBlock(consumer) ||
      !sisal::sameBound(producer.getLower(), consumer.getLower()) ||
      !sisal::sameBound(producer.getUpper(), consumer.getUpper()))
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

  // A consumer check could trap before a later producer iteration. Only the
  // producer can trap here, and its checks retain their original order.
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

struct FuseArrayMapsPass
    : PassWrapper<FuseArrayMapsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseArrayMapsPass)

  StringRef getArgument() const final { return "fuse-sisal-array-maps"; }
  StringRef getDescription() const final {
    return "Fuse consecutive elementwise SISAL array producers";
  }
  void runOnOperation() final {
    IRRewriter rewriter(&getContext());
    SmallVector<sisal::ArrayOfOp> maps;
    getOperation().walk([&](sisal::ArrayOfOp map) { maps.push_back(map); });
    // Only an earlier producer in the same block is erased. Processing maps
    // in source order also lets the fused map feed the next one in a chain.
    for (auto map : maps)
      fuse(rewriter, map);
  }
};

struct FuseArrayReductionPass
    : PassWrapper<FuseArrayReductionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseArrayReductionPass)

  StringRef getArgument() const final { return "fuse-sisal-array-reduction"; }
  StringRef getDescription() const final {
    return "Fuse array producers into ordered real sums and numeric extrema";
  }
  void runOnOperation() final {
    IRRewriter rewriter(&getContext());
    SmallVector<Operation *> consumers;
    getOperation().walk([&](Operation *op) {
      if (isa<sisal::OrderedSumOp, sisal::OrderedGreatestOp,
              sisal::OrderedLeastOp>(op))
        consumers.push_back(op);
    });
    // Rewriting also erases the following deallocation, which a walk may have
    // already saved as its next operation.
    for (Operation *op : consumers) {
      if (auto sum = dyn_cast<sisal::OrderedSumOp>(op)) {
        // Checked addition can trap before a later producer iteration.
        if (sum.getSum().getType().isF32())
          fuse(rewriter, sum);
      } else if (auto greatest = dyn_cast<sisal::OrderedGreatestOp>(op)) {
        fuse(rewriter, greatest);
      } else {
        fuse(rewriter, cast<sisal::OrderedLeastOp>(op));
      }
    }
  }
};
} // namespace

std::unique_ptr<Pass> sisal::createFuseArrayMapsPass() {
  return std::make_unique<FuseArrayMapsPass>();
}

void sisal::registerFuseArrayMapsPass() {
  PassRegistration<FuseArrayMapsPass>();
}

std::unique_ptr<Pass> sisal::createFuseArrayReductionPass() {
  return std::make_unique<FuseArrayReductionPass>();
}

void sisal::registerFuseArrayReductionPass() {
  PassRegistration<FuseArrayReductionPass>();
}
