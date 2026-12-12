#include "Codegen.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <algorithm>
#include <unordered_map>

using namespace mlir;

namespace sisal {
namespace {
struct ArrayValue {
  Value storage, origin;
};

class Emitter {
public:
  Emitter(MLIRContext &context, std::string_view path, std::string_view source)
      : builder(&context), filename(builder.getStringAttr(path)) {
    lines.push_back(0);
    for (size_t i = 0; i < source.size(); ++i)
      if (source[i] == '\n')
        lines.push_back(i + 1);
  }

  void function(const ir::Function &fn, ModuleOp module) {
    values.clear();
    arrays.clear();
    SmallVector<Type> parameters;
    for (auto parameter : fn.parameters) {
      parameters.push_back(type(parameter.type));
      if (parameter.type.array)
        parameters.push_back(builder.getI32Type());
    }
    builder.setInsertionPointToEnd(module.getBody());
    Location loc = location(fn.start);
    auto function = builder.create<func::FuncOp>(
        loc, "sisal_" + fn.name,
        builder.getFunctionType(parameters, type(fn.body.result.type)));
    function->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    auto *entry = function.addEntryBlock();
    unsigned arg = 0;
    for (auto parameter : fn.parameters) {
      Value value = entry->getArgument(arg++);
      values.emplace(parameter.id, value);
      if (parameter.type.array)
        arrays.emplace(parameter.id,
                       ArrayValue{value, entry->getArgument(arg++)});
    }
    builder.setInsertionPointToStart(entry);
    Value result = block(fn.body);
    builder.create<func::ReturnOp>(loc, result);
  }

private:
  OpBuilder builder;
  StringAttr filename;
  std::vector<size_t> lines;
  std::unordered_map<size_t, Value> values;
  std::unordered_map<size_t, ArrayValue> arrays;

  Location location(size_t start) {
    auto line = std::upper_bound(lines.begin(), lines.end(), start);
    size_t index = std::distance(lines.begin(), line) - 1;
    return FileLineColLoc::get(filename, index + 1, start - lines[index] + 1);
  }
  Type type(ir::Type value) {
    Type scalar = value.scalar == Scalar::Integer ? Type(builder.getI32Type())
                                                  : Type(builder.getF32Type());
    if (value.array)
      return MemRefType::get({ShapedType::kDynamic}, scalar);
    return scalar;
  }
  Value get(ir::Value value) { return values.at(value.id); }

  Value arithmetic(Location loc, Operator op, Value left, Value right) {
    if (left.getType().isF32()) {
      switch (op) {
      case Operator::Add:
        return builder.create<arith::AddFOp>(loc, left, right);
      case Operator::Subtract:
        return builder.create<arith::SubFOp>(loc, left, right);
      case Operator::Multiply:
        return builder.create<arith::MulFOp>(loc, left, right);
      }
    }
    // Each binary i32 arithmetic result fits in i64 before checking truncation.
    Value lhs = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), left);
    Value rhs =
        builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), right);
    Value wide;
    switch (op) {
    case Operator::Add:
      wide = builder.create<arith::AddIOp>(loc, lhs, rhs);
      break;
    case Operator::Subtract:
      wide = builder.create<arith::SubIOp>(loc, lhs, rhs);
      break;
    case Operator::Multiply:
      wide = builder.create<arith::MulIOp>(loc, lhs, rhs);
      break;
    }
    Value result =
        builder.create<arith::TruncIOp>(loc, builder.getI32Type(), wide);
    Value check =
        builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), result);
    Value fits = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                               wide, check);
    builder.create<cf::AssertOp>(loc, fits, "integer overflow");
    return result;
  }

  Value load(Location loc, const ir::Load &load) {
    auto array = arrays.at(load.array.id);
    Value index = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(),
                                                 get(load.index));
    Value lower =
        builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), array.origin);
    Value offset = builder.create<arith::SubIOp>(loc, index, lower);
    Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value size = builder.create<memref::DimOp>(loc, array.storage, zero);
    Value length =
        builder.create<arith::IndexCastUIOp>(loc, builder.getI64Type(), size);
    // Unsigned comparison rejects negative offsets as well.
    Value valid = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                offset, length);
    builder.create<cf::AssertOp>(loc, valid, "array index out of bounds");
    Value pos =
        builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), offset);
    return builder.create<memref::LoadOp>(loc, array.storage, ValueRange{pos});
  }

  Value range(Location loc, ir::Value result, const ir::Range &range) {
    // Widen before converting the inclusive upper bound to an exclusive bound.
    Value lower = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(),
                                                 get(range.lower));
    Value upper = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(),
                                                 get(range.upper));
    Value step = builder.create<arith::ConstantIntOp>(loc, 1, 64);
    Value end = builder.create<arith::AddIOp>(loc, upper, step);
    if (result.type.array)
      return arrayOf(loc, result, range, lower, end, step);
    Type scalar = type(result.type);
    Value zero =
        builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(scalar));
    auto loop = builder.create<scf::ForOp>(
        loc, lower, end, step, ValueRange{zero},
        [&](OpBuilder &, Location loc, Value iv, ValueRange args) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToEnd(iv.getParentBlock());
          values[range.index.id] =
              builder.create<arith::TruncIOp>(loc, builder.getI32Type(), iv);
          Value term = block(range.body);
          Value next = arithmetic(loc, Operator::Add, args.front(), term);
          if (scalar.isF32()) {
            // Starting from the first term preserves a singleton negative zero.
            Value first = builder.create<arith::CmpIOp>(
                loc, arith::CmpIPredicate::eq, iv, lower);
            next = builder.create<arith::SelectOp>(loc, first, term, next);
          }
          builder.create<scf::YieldOp>(loc, next);
        });
    return loop.getResult(0);
  }

  Value arrayOf(Location loc, ir::Value result, const ir::Range &range,
                Value lower, Value end, Value step) {
    Value nonempty = builder.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt, lower, end);
    Value span = builder.create<arith::SubIOp>(loc, end, lower);
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 64);
    Value count = builder.create<arith::SelectOp>(loc, nonempty, span, zero);
    Value size =
        builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), count);
    Value one = builder.create<arith::ConstantIntOp>(loc, 1, 32);
    Value origin =
        builder.create<arith::SelectOp>(loc, nonempty, get(range.lower), one);
    Value array = builder.create<memref::AllocOp>(
        loc, cast<MemRefType>(type(result.type)), ValueRange{size});
    Value address =
        builder.create<memref::ExtractAlignedPointerAsIndexOp>(loc, array);
    Value null = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value allocated = builder.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, address, null);
    Value empty = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                count, zero);
    // A zero-length allocation may legally return null.
    Value ok = builder.create<arith::OrIOp>(loc, allocated, empty);
    builder.create<cf::AssertOp>(loc, ok, "array allocation failed");
    builder.create<scf::ForOp>(
        loc, lower, end, step, ValueRange{},
        [&](OpBuilder &, Location loc, Value iv, ValueRange) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToEnd(iv.getParentBlock());
          values[range.index.id] =
              builder.create<arith::TruncIOp>(loc, builder.getI32Type(), iv);
          Value term = block(range.body);
          Value offset = builder.create<arith::SubIOp>(loc, iv, lower);
          Value pos = builder.create<arith::IndexCastOp>(
              loc, builder.getIndexType(), offset);
          builder.create<memref::StoreOp>(loc, term, array, ValueRange{pos});
          builder.create<scf::YieldOp>(loc);
        });
    arrays[result.id] = {array, origin};
    return array;
  }

  Value block(const ir::Block &block) {
    for (const auto &inst : block.instructions) {
      Location loc = location(inst.start);
      Value result;
      if (auto integer = std::get_if<int32_t>(&inst.operation))
        result = builder.create<arith::ConstantIntOp>(loc, *integer, 32);
      else if (auto real = std::get_if<float>(&inst.operation))
        result = builder.create<arith::ConstantFloatOp>(
            loc, llvm::APFloat(*real), builder.getF32Type());
      else if (auto binary = std::get_if<ir::Binary>(&inst.operation))
        result =
            arithmetic(loc, binary->op, get(binary->left), get(binary->right));
      else if (auto read = std::get_if<ir::Load>(&inst.operation))
        result = load(loc, *read);
      else
        result = range(loc, inst.result,
                       *std::get<std::unique_ptr<ir::Range>>(inst.operation));
      values[inst.result.id] = result;
    }
    // All block results are scalars, so locally created arrays have had their
    // last use.
    for (const auto &inst : block.instructions)
      if (inst.result.type.array &&
          std::holds_alternative<std::unique_ptr<ir::Range>>(inst.operation))
        builder.create<memref::DeallocOp>(location(inst.start),
                                          get(inst.result));
    return get(block.result);
  }
};
} // namespace

OwningOpRef<ModuleOp> emit(const std::vector<ir::Function> &functions,
                           MLIRContext &context, std::string_view path,
                           std::string_view source) {
  OwningOpRef<ModuleOp> module(ModuleOp::create(UnknownLoc::get(&context)));
  Emitter emitter(context, path, source);
  for (const auto &fn : functions)
    emitter.function(fn, *module);
  return module;
}
} // namespace sisal
