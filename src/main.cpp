#include "CHeader.h"
#include "Check.h"
#include "Codegen.h"
#include "Diagnostic.h"
#include "GPU.h"
#include "LLVM.h"
#include "Parser.h"
#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
constexpr std::string_view usage =
    "usage: sisalc [-O0|-O1] [--parallel] "
    "<--check|--emit-header|--emit-sisal|--emit-mlir|"
    "--emit-gpu|--emit-spirv|--emit-llvm|--emit-obj> <source.sis|->";

int run(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage << '\n';
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--version") {
    std::cout << "sisalc (LLVM " << LLVM_VERSION_STRING << ")\n";
    return 0;
  }
  int first = 1;
  std::string_view level;
  auto maps = sisal::MapLowering::Sequential;
  while (first < argc) {
    std::string_view option(argv[first]);
    if ((option == "-O0" || option == "-O1") && level.empty())
      level = option;
    else if (option == "--parallel" && maps == sisal::MapLowering::Sequential)
      maps = sisal::MapLowering::Parallel;
    else
      break;
    ++first;
  }
  bool optimize = level == "-O1";
  if (argc - first != 2) {
    std::cerr << usage << '\n';
    return 1;
  }
  std::string_view mode(argv[first]);
  bool device = mode == "--emit-gpu" || mode == "--emit-spirv";
  if (!device && mode != "--check" && mode != "--emit-mlir" &&
      mode != "--emit-sisal" && mode != "--emit-llvm" && mode != "--emit-obj" &&
      mode != "--emit-header") {
    std::cerr << usage << '\n';
    return 1;
  }
  const char *path = argv[first + 1];
  auto input = llvm::MemoryBuffer::getFileOrSTDIN(path);
  if (!input) {
    std::cerr << path << ": " << input.getError().message() << '\n';
    return 1;
  }
  std::string_view source((*input)->getBufferStart(),
                          (*input)->getBufferSize());
  try {
    auto functions = sisal::check(sisal::parse(source));
    if (mode == "--check")
      return 0;
    if (mode == "--emit-header") {
      sisal::emitCHeader(functions, std::cout);
      std::cout.flush();
      if (!std::cout)
        throw std::runtime_error("failed to write C header");
      return 0;
    }
    mlir::DialectRegistry registry;
    mlir::func::registerInlinerExtension(registry);
    mlir::MLIRContext context(registry);
    context.loadDialect<sisal::SisalDialect, mlir::arith::ArithDialect,
                        mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                        mlir::math::MathDialect, mlir::memref::MemRefDialect,
                        mlir::scf::SCFDialect>();
    auto module = sisal::emit(functions, context, path, source);
    if (mlir::failed(mlir::verify(*module)))
      return 1;
    if (optimize || mode != "--emit-sisal") {
      mlir::PassManager passes(&context);
      if (optimize) {
        passes.addPass(mlir::createInlinerPass());
        passes.addPass(sisal::createFuseArrayMapsPass());
        passes.addPass(sisal::createFuseArrayReductionPass());
      }
      if (device)
        passes.addPass(mlir::createCanonicalizerPass());
      else if (mode != "--emit-sisal")
        passes.addPass(sisal::createLowerToSCFPass(optimize, maps));
      if (mlir::failed(passes.run(*module)))
        return 1;
    }
    if (device && mlir::failed(sisal::lowerToGPU(*module)))
      return 1;
    if (mode == "--emit-spirv")
      return mlir::succeeded(sisal::emitSPIRV(*module)) ? 0 : 1;
    if (mode == "--emit-obj")
      return mlir::succeeded(sisal::emitObject(*module)) ? 0 : 1;
    if (mode == "--emit-llvm")
      return mlir::succeeded(sisal::emitLLVM(*module)) ? 0 : 1;
    module->print(llvm::outs(), mlir::OpPrintingFlags().enableDebugInfo());
    llvm::outs() << '\n';
    llvm::outs().flush();
    return llvm::outs().has_error() ? 1 : 0;
  } catch (const sisal::Diagnostic &error) {
    auto prefix = source.substr(0, error.start);
    size_t line = std::count(prefix.begin(), prefix.end(), '\n') + 1;
    size_t lineStart = prefix.rfind('\n');
    size_t column = 1;
    for (size_t i = lineStart == std::string_view::npos ? 0 : lineStart + 1;
         i < prefix.size(); ++i)
      if ((static_cast<unsigned char>(prefix[i]) & 0xC0) != 0x80)
        ++column;
    std::cerr << path << ':' << line << ':' << column
              << ": error: " << error.what() << '\n';
    return 1;
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "sisalc: " << error.what() << '\n';
    return 1;
  }
}
