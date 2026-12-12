cmake_minimum_required(VERSION 3.20)
project(SisalMLIR LANGUAGES C CXX)

find_package(MLIR 18.1.3 EXACT REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddMLIR)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS Sisal.td)
mlir_tablegen(SisalDialect.h.inc -gen-dialect-decls -dialect=sisal)
mlir_tablegen(SisalDialect.cpp.inc -gen-dialect-defs -dialect=sisal)
mlir_tablegen(SisalOps.h.inc -gen-op-decls)
mlir_tablegen(SisalOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(SisalIncGen)

add_executable(sisal-opt sisal-opt.cpp Sisal.cpp LowerToSCF.cpp)
add_dependencies(sisal-opt SisalIncGen)
target_link_libraries(sisal-opt PRIVATE MLIROptLib MLIRArithDialect MLIRControlFlowDialect
                      MLIRFuncDialect MLIRMemRefDialect MLIRSCFDialect)
