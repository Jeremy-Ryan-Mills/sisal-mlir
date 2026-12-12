#include "Check.h"
#include "Codegen.h"
#include "Diagnostic.h"
#include "Parser.h"
#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <iostream>

namespace {
constexpr std::string_view usage =
    "usage: sisalc <--check|--emit-sisal|--emit-mlir> <source.sis|->";

int run(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage << '\n';
    return 0;
  }
  if (argc != 3 || (std::string_view(argv[1]) != "--check" &&
                    std::string_view(argv[1]) != "--emit-mlir" &&
                    std::string_view(argv[1]) != "--emit-sisal")) {
    std::cerr << usage << '\n';
    return 1;
  }
  auto input = llvm::MemoryBuffer::getFileOrSTDIN(argv[2]);
  if (!input) {
    std::cerr << argv[2] << ": " << input.getError().message() << '\n';
    return 1;
  }
  std::string_view source((*input)->getBufferStart(),
                          (*input)->getBufferSize());
  try {
    auto functions = sisal::check(sisal::parse(source));
    if (std::string_view(argv[1]) == "--check")
      return 0;
    mlir::MLIRContext context;
    context.loadDialect<sisal::SisalDialect, mlir::arith::ArithDialect,
                        mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                        mlir::memref::MemRefDialect, mlir::scf::SCFDialect>();
    auto module = sisal::emit(functions, context, argv[2], source);
    if (mlir::failed(mlir::verify(*module)))
      return 1;
    if (std::string_view(argv[1]) == "--emit-mlir") {
      mlir::PassManager passes(&context);
      passes.addPass(sisal::createLowerToSCFPass());
      if (mlir::failed(passes.run(*module)))
        return 1;
    }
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
    std::cerr << argv[2] << ':' << line << ':' << column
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
