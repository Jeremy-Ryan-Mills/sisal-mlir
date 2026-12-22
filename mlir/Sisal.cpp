#include "Sisal.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/InliningUtils.h"

using namespace mlir;

#include "SisalDialect.cpp.inc"
#define GET_OP_CLASSES
#include "SisalOps.cpp.inc"

namespace {
struct SisalInlinerInterface : DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Region *dest, Region *source, bool,
                       IRMapping &) const override {
    // Range bodies are single-block regions. Inline at the call site so checked
    // reads and allocations retain their original execution order and scope.
    return isa<sisal::ArrayOfOp, sisal::OrderedSumOp, sisal::OrderedGreatestOp,
               sisal::OrderedLeastOp>(dest->getParentOp()) &&
           llvm::hasSingleElement(*source);
  }

  bool isLegalToInline(Operation *op, Region *, bool,
                       IRMapping &) const override {
    return isa<sisal::ArrayOfOp, sisal::OrderedSumOp, sisal::OrderedGreatestOp,
               sisal::OrderedLeastOp, sisal::LoadOp, sisal::YieldOp>(op);
  }
};
} // namespace

void sisal::SisalDialect::initialize() {
  addInterfaces<SisalInlinerInterface>();
  addOperations<
#define GET_OP_LIST
#include "SisalOps.cpp.inc"
      >();
}

static LogicalResult verifyRangeBody(Operation *op, Block &body, Type element) {
  if (body.getNumArguments() != 1 ||
      !body.getArgument(0).getType().isSignlessInteger(32))
    return op->emitOpError("body must take one i32 logical index");
  auto yield = dyn_cast<sisal::YieldOp>(body.getTerminator());
  if (!yield)
    return op->emitOpError("body must end with sisal.yield");
  if (yield.getValue().getType() != element)
    return op->emitOpError("body must yield ") << element;
  return success();
}

LogicalResult sisal::OrderedSumOp::verifyRegions() {
  return verifyRangeBody(*this, getBody().front(), getSum().getType());
}

LogicalResult sisal::OrderedGreatestOp::verifyRegions() {
  return verifyRangeBody(*this, getBody().front(), getGreatest().getType());
}

LogicalResult sisal::OrderedLeastOp::verifyRegions() {
  return verifyRangeBody(*this, getBody().front(), getLeast().getType());
}

LogicalResult sisal::ArrayOfOp::verify() {
  MemRefType type = getArray().getType();
  if (!type.isDynamicDim(0) || !type.getLayout().isIdentity() ||
      type.getMemorySpace())
    return emitOpError("array must have dynamic length, identity layout and "
                       "default memory space");
  return success();
}

LogicalResult sisal::ArrayOfOp::verifyRegions() {
  return verifyRangeBody(*this, getBody().front(),
                         getArray().getType().getElementType());
}

LogicalResult sisal::LoadOp::verify() {
  if (getValue().getType() != getArray().getType().getElementType())
    return emitOpError("result must match the array element type");
  return success();
}
