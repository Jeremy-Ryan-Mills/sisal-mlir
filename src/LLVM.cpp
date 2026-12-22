#include "LLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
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

namespace {
std::unique_ptr<llvm::Module> lowerModule(mlir::ModuleOp module,
                                          llvm::LLVMContext &llvmContext) {
  auto &context = *module.getContext();
  mlir::PassManager passes(&context);
  passes.addPass(mlir::createConvertSCFToCFPass());
  // Preserve constant dimension indices until memref lowering. Converting
  // arithmetic first can introduce per-iteration metadata stack allocations.
  passes.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  passes.addPass(mlir::createConvertMathToLLVMPass());
  passes.addPass(mlir::createArithToLLVMConversionPass());
  passes.addPass(mlir::createConvertFuncToLLVMPass());
  passes.addPass(mlir::createConvertControlFlowToLLVMPass());
  passes.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(passes.run(module)))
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
