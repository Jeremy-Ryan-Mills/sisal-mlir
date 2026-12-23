#include "GPU.h"
#include "GPUABI.h"
#include "RangeUtils.h"
#include "Sisal.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"

using namespace mlir;

namespace {
struct MapKernel {
  sisal::ArrayOfOp map;
  SmallVector<Value> arrays, scalars;
};

LogicalResult checkInputs(func::FuncOp function, MapKernel &kernel,
                          llvm::DenseMap<Value, Value> &origins) {
  auto args = function.getArguments();
  if (args.size() < 4 || !args.back().getType().isInteger(32) ||
      !args[args.size() - 2].getType().isInteger(32))
    return function.emitError("GPU maps require real arrays, optional real "
                              "scalars and two final integer bounds");

  // The frontend follows each borrowed memref with its logical origin.
  auto parameters = args.drop_back(2);
  while (!parameters.empty()) {
    Value arg = parameters.front();
    parameters = parameters.drop_front();
    if (arg.getType().isF32()) {
      kernel.scalars.push_back(arg);
      continue;
    }
    auto type = dyn_cast<MemRefType>(arg.getType());
    if (!type || !type.getElementType().isF32() || parameters.empty() ||
        !parameters.front().getType().isInteger(32))
      return function.emitError(
          "GPU map inputs must be real arrays or real scalars");
    kernel.arrays.push_back(arg);
    origins[arg] = parameters.front();
    parameters = parameters.drop_front();
  }
  if (kernel.arrays.empty())
    return function.emitError("GPU maps require at least one real array");
  return success();
}

LogicalResult checkKernel(func::FuncOp function, MapKernel &kernel) {
  Block &entry = function.getBody().front();
  auto result = cast<func::ReturnOp>(entry.getTerminator());
  if (result.getNumOperands() == 2)
    kernel.map = result.getOperand(0).getDefiningOp<sisal::ArrayOfOp>();
  auto map = kernel.map;
  if (!map || result.getOperand(1) != map.getOrigin() ||
      !map.getArray().getType().getElementType().isF32())
    return function.emitError(
        "GPU maps must return a real array built by a range");
  llvm::DenseMap<Value, Value> origins;
  if (failed(checkInputs(function, kernel, origins)))
    return failure();
  auto args = function.getArguments();
  if (map.getLower() != args[args.size() - 2] || map.getUpper() != args.back())
    return map.emitError(
        "GPU map range must use the two final integer parameters");
  for (Operation &op : entry.without_terminator())
    if (&op != map && !isa<arith::ConstantOp>(op))
      return op.emitError(
          "GPU emission requires a single map with no other work");

  Block &body = map.getBody().front();
  for (Operation &op : body.without_terminator()) {
    if (auto load = dyn_cast<sisal::LoadOp>(op)) {
      if (load.getIndex() != body.getArgument(0) ||
          origins.lookup(load.getArray()) != load.getOrigin())
        return load.emitError(
            "GPU reads must access an input at the loop index");
    } else if (!sisal::nonTrappingScalar(op)) {
      return op.emitError(
          "GPU map requires nontrapping elementwise operations");
    }
  }
  return success();
}

Value parameter(OpBuilder &builder, Location loc, Value params, int64_t slot) {
  Value pos = builder.create<arith::ConstantIndexOp>(loc, slot);
  return builder.create<memref::LoadOp>(loc, params, ValueRange{pos});
}

void emitKernel(OpBuilder &builder, func::FuncOp function, MapKernel &kernel) {
  Location loc = kernel.map.getLoc();
  auto device = builder.create<gpu::GPUModuleOp>(loc, "sisal_device");
  builder.setInsertionPointToStart(device.getBody());
  // Inputs and output use separate buffers. Pack the count and f32 bit
  // patterns into one buffer so scalars do not consume individual bindings.
  SmallVector<Type> types(kernel.arrays.size() + 1,
                          kernel.map.getArray().getType());
  int64_t slots = 1 + kernel.scalars.size();
  types.push_back(MemRefType::get({slots}, builder.getI32Type()));
  auto gpuFunc =
      builder.create<gpu::GPUFuncOp>(function.getLoc(), function.getName(),
                                     builder.getFunctionType(types, {}));
  gpuFunc->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                   builder.getUnitAttr());
  gpuFunc->setAttr(
      gpu::GPUFuncOp::getKnownBlockSizeAttrName(),
      builder.getDenseI32ArrayAttr({sisal::mapWorkgroupSize, 1, 1}));
  builder.setInsertionPointToStart(&gpuFunc.getBody().front());

  IRMapping mapping;
  auto args = gpuFunc.getArguments();
  mapping.map(kernel.arrays, args.take_front(kernel.arrays.size()));
  Value output = args[kernel.arrays.size()];
  Value params = args.back();
  Value count = parameter(builder, loc, params, 0);
  Value pos = builder.create<gpu::GlobalIdOp>(loc, gpu::Dimension::x);
  Value index =
      builder.create<arith::IndexCastUIOp>(loc, builder.getI32Type(), pos);
  Value active = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                               index, count);
  builder.create<scf::IfOp>(loc, active, [&](OpBuilder &b, Location loc) {
    for (auto [i, scalar] : llvm::enumerate(kernel.scalars)) {
      Value bits = parameter(b, loc, params, i + 1);
      mapping.map(scalar,
                  b.create<arith::BitcastOp>(loc, b.getF32Type(), bits));
    }
    for (auto constant : function.getOps<arith::ConstantOp>())
      b.clone(*constant, mapping);
    Block &body = kernel.map.getBody().front();
    for (Operation &op : body.without_terminator()) {
      if (auto load = dyn_cast<sisal::LoadOp>(op)) {
        Value array = mapping.lookup(load.getArray());
        mapping.map(
            load.getValue(),
            b.create<memref::LoadOp>(load.getLoc(), array, ValueRange{pos}));
      } else {
        b.clone(op, mapping);
      }
    }
    Value term = cast<sisal::YieldOp>(body.getTerminator()).getValue();
    b.create<memref::StoreOp>(loc, mapping.lookup(term), output,
                              ValueRange{pos});
    b.create<scf::YieldOp>(loc);
  });
  builder.create<gpu::ReturnOp>(loc);
}
} // namespace

LogicalResult sisal::lowerToGPU(ModuleOp module) {
  auto functions = module.getOps<func::FuncOp>();
  if (functions.empty())
    return module.emitError("GPU emission requires exactly one SISAL function");
  if (!llvm::hasSingleElement(functions))
    return (*std::next(functions.begin()))
        .emitError("GPU emission requires exactly one SISAL function");
  auto function = *functions.begin();
  MapKernel kernel;
  if (failed(checkKernel(function, kernel)))
    return failure();
  module.getContext()->getOrLoadDialect<gpu::GPUDialect>();
  OpBuilder builder(function);
  module->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                  builder.getUnitAttr());
  emitKernel(builder, function, kernel);
  function.erase();
  return verify(module);
}
