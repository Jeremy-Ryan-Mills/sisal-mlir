#include "LLVM.h"
#include "RuntimeChecks.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include <limits>

namespace {
using namespace mlir;

Value nonNull(OpBuilder &builder, Location loc, Value ptr) {
  Value null = builder.create<LLVM::ZeroOp>(loc, ptr.getType());
  return builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, ptr, null);
}

void checkDescriptor(OpBuilder &builder, LLVM::LoadOp load) {
  Location loc = load.getLoc();
  MemRefDescriptor array(load.getResult());
  Value length = array.size(builder, loc, 0);
  auto constant = [&](int64_t value) {
    return builder.create<LLVM::ConstantOp>(loc, length.getType(), value);
  };
  auto equal = [&](Value lhs, Value rhs) {
    return builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, lhs, rhs);
  };
  // Both supported element types are 32 bits. The unsigned comparison also
  // rejects negative lengths before a load or a byte-count calculation.
  constexpr int64_t elementBytes = 4;
  Value limit = constant(std::numeric_limits<int64_t>::max() / elementBytes);
  Value valid = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule,
                                             length, limit);
  builder.create<cf::AssertOp>(loc, valid, "invalid array length");
  Value zero = constant(0);
  builder.create<cf::AssertOp>(loc, equal(array.offset(builder, loc), zero),
                               "array offset must be zero");
  builder.create<cf::AssertOp>(
      loc, equal(array.stride(builder, loc, 0), constant(1)),
      "array stride must be one");

  Value aligned = array.alignedPtr(builder, loc);
  Value storage = builder.create<LLVM::AndOp>(
      loc, nonNull(builder, loc, array.allocatedPtr(builder, loc)),
      nonNull(builder, loc, aligned));
  Value address =
      builder.create<LLVM::PtrToIntOp>(loc, length.getType(), aligned);
  Value lowBits =
      builder.create<LLVM::AndOp>(loc, address, constant(elementBytes - 1));
  Value usable =
      builder.create<LLVM::AndOp>(loc, storage, equal(lowBits, zero));
  Value ok = builder.create<LLVM::OrOp>(loc, equal(length, zero), usable);
  builder.create<cf::AssertOp>(loc, ok, "invalid array storage");
}

void checkCInterfaces(ModuleOp module) {
  // Only C callers pass pointers to descriptors. Check the actual fields in
  // the generated wrappers before the identity-layout memref assumptions apply.
  for (auto function : module.getOps<LLVM::LLVMFuncOp>()) {
    if (!function.getSymName().starts_with("_mlir_ciface_sisal_"))
      continue;
    Block &entry = function.getBody().front();
    OpBuilder builder = OpBuilder::atBlockBegin(&entry);
    for (Value arg : entry.getArguments()) {
      if (isa<LLVM::LLVMPointerType>(arg.getType()))
        builder.create<cf::AssertOp>(function.getLoc(),
                                     nonNull(builder, function.getLoc(), arg),
                                     "null array descriptor or result pointer");
    }
    // Each input descriptor is loaded once. Array results are output slots.
    for (auto load : entry.getOps<LLVM::LoadOp>()) {
      builder.setInsertionPointAfter(load);
      checkDescriptor(builder, load);
    }
  }
}

std::unique_ptr<llvm::Module> lowerModule(mlir::ModuleOp module,
                                          llvm::LLVMContext &llvmContext) {
  auto &context = *module.getContext();
  mlir::PassManager controlFlow(&context);
  controlFlow.addPass(mlir::createConvertSCFToCFPass());
  if (mlir::failed(controlFlow.run(module)))
    return nullptr;
  sisal::lowerRuntimeChecks(module);
  mlir::PassManager passes(&context);
  // Preserve constant dimension indices until memref lowering. Converting
  // arithmetic first can introduce per-iteration metadata stack allocations.
  passes.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  passes.addPass(mlir::createConvertMathToLLVMPass());
  passes.addPass(mlir::createArithToLLVMConversionPass());
  passes.addPass(mlir::createConvertFuncToLLVMPass());
  if (mlir::failed(passes.run(module)))
    return nullptr;
  checkCInterfaces(module);
  sisal::lowerRuntimeChecks(module);
  mlir::PassManager finish(&context);
  finish.addPass(mlir::createConvertControlFlowToLLVMPass());
  finish.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(finish.run(module)))
    return nullptr;

  mlir::registerBuiltinDialectTranslation(context);
  mlir::registerLLVMDialectTranslation(context);
  auto llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext, "sisal");
  if (!llvmModule)
    return nullptr;
  if (llvm::verifyModule(*llvmModule, &llvm::errs()))
    return nullptr;
  return llvmModule;
}
} // namespace

mlir::LogicalResult sisal::emitLLVM(mlir::ModuleOp module) {
  llvm::LLVMContext context;
  auto llvmModule = lowerModule(module, context);
  if (!llvmModule)
    return mlir::failure();
  llvmModule->print(llvm::outs(), nullptr);
  llvm::outs().flush();
  return mlir::success(!llvm::outs().has_error());
}

mlir::LogicalResult sisal::emitObject(mlir::ModuleOp module) {
  if (llvm::InitializeNativeTarget() ||
      llvm::InitializeNativeTargetAsmPrinter())
    return module.emitError("LLVM native target initialization failed");
  std::string triple = llvm::sys::getDefaultTargetTriple();
  std::string error;
  auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target)
    return module.emitError(error);
  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      triple, "generic", "", llvm::TargetOptions(), llvm::Reloc::PIC_,
      std::nullopt, llvm::CodeGenOptLevel::Aggressive));
  if (!machine)
    return module.emitError("LLVM target cannot generate machine code");
  auto layout = machine->createDataLayout();
  if (layout.getPointerSizeInBits() != 64)
    return module.emitError("native object emission requires a 64-bit target");

  llvm::LLVMContext context;
  auto llvmModule = lowerModule(module, context);
  if (!llvmModule)
    return mlir::failure();
  llvmModule->setTargetTriple(triple);
  llvmModule->setDataLayout(layout);

  // Object emission needs a seekable stream. Buffer it so stdout also works
  // through a pipe, and compilation failures cannot emit a partial object.
  llvm::SmallVector<char, 0> bytes;
  llvm::raw_svector_ostream output(bytes);
  llvm::legacy::PassManager codegen;
  if (machine->addPassesToEmitFile(codegen, output, nullptr,
                                   llvm::CodeGenFileType::ObjectFile, false))
    return module.emitError("LLVM target cannot emit object files");
  codegen.run(*llvmModule);
  llvm::outs().write(bytes.data(), bytes.size());
  llvm::outs().flush();
  return mlir::success(!llvm::outs().has_error());
}
