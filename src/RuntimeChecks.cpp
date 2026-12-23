#include "RuntimeChecks.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

namespace {
std::string diagnostic(cf::AssertOp check) {
  std::string text;
  if (auto source = check.getLoc()->findInstanceOf<FileLineColLoc>()) {
    text = source.getFilename().str() + ":" + std::to_string(source.getLine()) +
           ":" + std::to_string(source.getColumn()) + ": ";
  }
  return text + "runtime error: " + check.getMsg().str();
}

// lowerLoad checks (index - origin) <u length in i64. Compute the inclusive
// upper bound only on failure, before lowering obscures the logical indices.
SmallVector<Value, 3> boundsArguments(OpBuilder &builder, cf::AssertOp check) {
  auto cmp = check.getArg().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
      !cmp.getLhs().getType().isInteger(64))
    return {};
  auto offset = cmp.getLhs().getDefiningOp<arith::SubIOp>();
  if (!offset)
    return {};
  Location loc = check.getLoc();
  Value origin = offset.getRhs();
  Value end = builder.create<arith::AddIOp>(loc, origin, cmp.getRhs());
  Value one = builder.create<arith::ConstantIntOp>(loc, 1, 64);
  Value upper = builder.create<arith::SubIOp>(loc, end, one);
  return {offset.getLhs(), origin, upper};
}
} // namespace

void sisal::lowerRuntimeChecks(ModuleOp module) {
  SmallVector<cf::AssertOp> checks;
  module.walk([&](cf::AssertOp check) { checks.push_back(check); });
  if (checks.empty())
    return;

  auto *context = module.getContext();
  context->getOrLoadDialect<LLVM::LLVMDialect>();
  OpBuilder builder(context);
  auto i32 = builder.getI32Type();
  auto ptr = LLVM::LLVMPointerType::get(context);
  auto print = LLVM::lookupOrCreateFn(module, "dprintf", {i32, ptr}, i32, true);
  auto terminate = LLVM::lookupOrCreateFn(module, "abort", {},
                                          LLVM::LLVMVoidType::get(context));
  SymbolTable symbols(module);
  llvm::StringMap<LLVM::GlobalOp> strings;
  auto stringAddress = [&](Location loc, StringRef text) {
    auto &global = strings[text];
    if (!global) {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(module.getBody());
      auto type =
          LLVM::LLVMArrayType::get(builder.getI8Type(), text.size() + 1);
      global = builder.create<LLVM::GlobalOp>(
          loc, type, true, LLVM::Linkage::Private, "sisal_message",
          builder.getStringAttr(text.str() + '\0'));
      symbols.insert(global);
    }
    return builder.create<LLVM::AddressOfOp>(loc, global);
  };

  for (auto check : checks) {
    Location loc = check.getLoc();
    Block *before = check->getBlock();
    Block *next = before->splitBlock(check);
    Block *failure = builder.createBlock(next);
    builder.setInsertionPointToEnd(before);
    builder.create<cf::CondBranchOp>(loc, check.getArg(), next, failure);

    builder.setInsertionPointToStart(failure);
    // Keep user-supplied filenames out of the printf format string.
    Value stderrFd = builder.create<LLVM::ConstantOp>(loc, i32, 2);
    auto bounds = boundsArguments(builder, check);
    StringRef format =
        bounds.empty() ? "%s\n" : "%s (index %lld, bounds [%lld, %lld])\n";
    SmallVector<Value> args{stderrFd, stringAddress(loc, format),
                            stringAddress(loc, diagnostic(check))};
    args.append(bounds);
    builder.create<LLVM::CallOp>(loc, print, args);
    builder.create<LLVM::CallOp>(loc, terminate, ValueRange{});
    builder.create<LLVM::UnreachableOp>(loc);
    check.erase();
  }
}
