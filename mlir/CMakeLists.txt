list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddMLIR)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS Sisal.td)
mlir_tablegen(SisalDialect.h.inc -gen-dialect-decls -dialect=sisal)
mlir_tablegen(SisalDialect.cpp.inc -gen-dialect-defs -dialect=sisal)
mlir_tablegen(SisalOps.h.inc -gen-op-decls)
mlir_tablegen(SisalOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(SisalIncGen)

add_library(SisalDialect Sisal.cpp LowerToSCF.cpp FuseArrays.cpp)
add_dependencies(SisalDialect SisalIncGen)
target_include_directories(SisalDialect PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(SisalDialect SYSTEM PUBLIC ${CMAKE_CURRENT_BINARY_DIR}
                           ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
target_link_libraries(SisalDialect PUBLIC MLIRArithDialect MLIRControlFlowDialect MLIRMathDialect
                      MLIRMemRefDialect MLIRSCFDialect MLIRPass MLIRTransformUtils)
target_compile_options(SisalDialect PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(sisal-opt sisal-opt.cpp)
target_link_libraries(sisal-opt PRIVATE SisalDialect MLIROptLib MLIRFuncDialect)
target_compile_options(sisal-opt PRIVATE -Wall -Wextra -Wpedantic -Werror)
