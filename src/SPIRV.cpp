#include "GPU.h"
#include "mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h"
#include "mlir/Conversion/MathToSPIRV/MathToSPIRVPass.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/SPIRV/SPIRVBinaryUtils.h"
#include "mlir/Target/SPIRV/Serialization.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
void configureShader(ModuleOp module) {
  auto *context = module.getContext();
  context->getOrLoadDialect<spirv::SPIRVDialect>();
  auto triple = spirv::VerCapExtAttr::get(
      spirv::Version::V_1_3, {spirv::Capability::Shader}, {}, context);
  auto target = spirv::TargetEnvAttr::get(
      triple, spirv::getDefaultResourceLimits(context),
      spirv::ClientAPI::Vulkan);
  module->setAttr(spirv::getTargetEnvAttrName(), target);
  module.walk([&](gpu::GPUFuncOp kernel) {
    auto size = kernel->getAttrOfType<DenseI32ArrayAttr>(
        gpu::GPUFuncOp::getKnownBlockSizeAttrName());
    kernel->setAttr(spirv::getEntryPointABIAttrName(),
                    spirv::getEntryPointABIAttr(context, size.asArrayRef()));
  });
}

// LLVM 18's serializer rejects NoContraction on SPIR-V operations. Insert
// these decorations in its annotation section to preserve separate rounding
// of operations such as scale * x + bias.
LogicalResult preserveRounding(spirv::ModuleOp shader,
                               SmallVectorImpl<uint32_t> &words) {
  using spirv::Opcode;
  SmallVector<uint32_t> annotations;
  size_t insertAt = 0;
  for (size_t pos = spirv::kHeaderWordCount; pos < words.size();) {
    uint32_t size = words[pos] >> 16;
    auto opcode = static_cast<Opcode>(words[pos] & 0xffff);
    if (!size || size > words.size() - pos)
      return shader.emitError("invalid serialized SPIR-V instruction length");
    if (opcode == Opcode::OpDecorate && !insertAt)
      insertAt = pos;
    if (opcode == Opcode::OpFMul || opcode == Opcode::OpFAdd ||
        opcode == Opcode::OpFSub) {
      // Binary arithmetic operands start with the result type and result ID.
      if (size != 5)
        return shader.emitError("invalid SPIR-V binary arithmetic instruction");
      annotations.append(
          {spirv::getPrefixedOpcode(3, Opcode::OpDecorate), words[pos + 2],
           static_cast<uint32_t>(spirv::Decoration::NoContraction)});
    }
    pos += size;
  }
  if (!insertAt)
    return shader.emitError("missing SPIR-V resource decorations");
  words.insert(words.begin() + insertAt, annotations.begin(),
               annotations.end());
  return success();
}
} // namespace

LogicalResult sisal::emitSPIRV(ModuleOp module) {
  configureShader(module);
  PassManager passes(module.getContext());
  passes.addPass(createConvertMathToSPIRVPass());
  passes.addPass(createConvertGPUToSPIRVPass());
  passes.addNestedPass<spirv::ModuleOp>(
      spirv::createSPIRVLowerABIAttributesPass());
  passes.addNestedPass<spirv::ModuleOp>(spirv::createSPIRVUpdateVCEPass());
  if (failed(passes.run(module)))
    return failure();

  auto shaders = module.getOps<spirv::ModuleOp>();
  if (!llvm::hasSingleElement(shaders))
    return module.emitError("expected one SPIR-V module after GPU conversion");
  auto shader = *shaders.begin();
  SmallVector<uint32_t> words;
  spirv::SerializationOptions options;
  options.emitDebugInfo = true;
  if (failed(spirv::serialize(shader, words, options)) ||
      failed(preserveRounding(shader, words)))
    return failure();
  llvm::outs().write(reinterpret_cast<const char *>(words.data()),
                     words.size() * sizeof(uint32_t));
  llvm::outs().flush();
  return success(!llvm::outs().has_error());
}
