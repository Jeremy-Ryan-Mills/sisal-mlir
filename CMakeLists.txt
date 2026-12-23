cmake_minimum_required(VERSION 3.20)
project(SisalMLIR LANGUAGES C CXX)

find_package(MLIR 18.1.3 EXACT REQUIRED CONFIG)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(mlir)

add_executable(sisalc src/main.cpp src/Parser.cpp src/Check.cpp src/Codegen.cpp
               src/LLVM.cpp src/RuntimeChecks.cpp src/CHeader.cpp src/GPU.cpp src/SPIRV.cpp)
target_include_directories(sisalc SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
target_link_libraries(sisalc PRIVATE SisalDialect MLIRArithDialect MLIRControlFlowDialect
                      MLIRFuncDialect MLIRFuncInlinerExtension MLIRTransforms
                      MLIRMemRefDialect MLIRSCFDialect MLIRGPUDialect
                      MLIRGPUToSPIRV MLIRMathToSPIRV MLIRSPIRVDialect MLIRSPIRVTransforms
                      MLIRSPIRVSerialization MLIRSPIRVBinaryUtils
                      MLIRSCFToControlFlow MLIRMemRefToLLVM MLIRArithToLLVM MLIRMathToLLVM
                      MLIRFuncToLLVM MLIRLLVMCommonConversion MLIRControlFlowToLLVM MLIRReconcileUnrealizedCasts
                      MLIRBuiltinToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation
                      MLIRTargetLLVMIRExport)
if(LLVM_LINK_LLVM_DYLIB)
  llvm_config(sisalc USE_SHARED nativecodegen)
else()
  llvm_config(sisalc nativecodegen)
endif()
target_compile_options(sisalc PRIVATE -Wall -Wextra -Wpedantic -Werror)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME frontend COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/frontend.py $<TARGET_FILE:sisalc>)
  set_tests_properties(frontend PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()
