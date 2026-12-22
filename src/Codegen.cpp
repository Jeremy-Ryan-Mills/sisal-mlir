#include "Codegen.h"
#include "Sisal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/Support/ErrorHandling.h"
#include <algorithm>
#include <limits>
#include <unordered_map>
#include <utility>

using namespace mlir;

namespace sisal {
namespace {
std::pair<arith::CmpIPredicate, arith::CmpFPredicate>
predicates(Comparison op) {
  switch (op) {
  case Comparison::Equal:
    return {arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ};
  case Comparison::NotEqual:
    return {arith::CmpIPredicate::ne, arith::CmpFPredicate::UNE};
  case Comparison::Less:
    return {arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT};
  case Comparison::LessEqual:
    return {arith::CmpIPredicate::sle, arith::CmpFPredicate::OLE};
  case Comparison::Greater:
    return {arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT};
  case Comparison::GreaterEqual:
    return {arith::CmpIPredicate::sge, arith::CmpFPredicate::OGE};
  }
  llvm_unreachable("unknown comparison operator");
}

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
    origins.clear();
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
        builder.getFunctionType(parameters, resultTypes(fn.body.result.type)));
    function->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    auto *entry = function.addEntryBlock();
    unsigned arg = 0;
    for (auto parameter : fn.parameters) {
      Value value = entry->getArgument(arg++);
      values.emplace(parameter.id, value);
      if (parameter.type.array)
        origins.emplace(parameter.id, entry->getArgument(arg++));
    }
    builder.setInsertionPointToStart(entry);
    Value result = block(fn.body);
    if (!fn.body.result.type.array) {
      builder.create<func::ReturnOp>(loc, result);
      return;
    }

    // Array results transfer ownership. A parameter (even through a let alias)
    // is borrowed, so it needs independent storage before it can escape.
    if (isa<BlockArgument>(result))
      result = copyArgument(loc, result);
    builder.create<func::ReturnOp>(
        loc, ValueRange{result, origins.at(fn.body.result.id)});
  }

private:
  OpBuilder builder;
  StringAttr filename;
  std::vector<size_t> lines;
  std::unordered_map<size_t, Value> values;
  std::unordered_map<size_t, Value> origins;

  Location location(size_t start) {
    auto line = std::upper_bound(lines.begin(), lines.end(), start);
    size_t index = std::distance(lines.begin(), line) - 1;
    return FileLineColLoc::get(filename, index + 1, start - lines[index] + 1);
  }
  Type type(ir::Type value) {
    Type scalar = value.scalar == Scalar::Integer ? Type(builder.getI32Type())
                                                  : Type(builder.getF32Type());
    if (value.scalar == Scalar::Boolean)
      scalar = builder.getI1Type();
    if (value.array)
      return MemRefType::get({ShapedType::kDynamic}, scalar);
    return scalar;
  }
  Value get(ir::Value value) { return values.at(value.id); }

  SmallVector<Type> resultTypes(ir::Type result) {
    if (result.array)
      return {type(result), builder.getI32Type()};
    return {type(result)};
  }

  Value copyArgument(Location loc, Value source) {
    auto type = cast<MemRefType>(source.getType());
    Value length = builder.create<memref::DimOp>(loc, source, 0);
    // Descriptor lengths come from the caller. Reject negative sizes and
    // lengths whose byte count cannot be represented by a native index.
    int64_t bytesPerElement = type.getElementTypeBitWidth() / 8;
    Value limit = builder.create<arith::ConstantIndexOp>(
        loc, std::numeric_limits<int64_t>::max() / bytesPerElement);
    Value valid = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule,
                                                length, limit);
    builder.create<cf::AssertOp>(loc, valid, "invalid array length");
    Value copy = allocateArray(builder, loc, type, length);
    builder.create<memref::CopyOp>(loc, source, copy);
    return copy;
  }

  Value divide(Location loc, Value numerator, Value divisor) {
    auto type = builder.getF32Type();
    Value zero =
        builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(type));
    Value nonzero = builder.create<arith::CmpFOp>(
        loc, arith::CmpFPredicate::UNE, divisor, zero);
    builder.create<cf::AssertOp>(loc, nonzero, "real division by zero");
    Value quotient = builder.create<arith::DivFOp>(loc, numerator, divisor);

    // A caller may supply an infinity. Only a newly infinite result overflows.
    Value positive = builder.create<arith::ConstantFloatOp>(
        loc, llvm::APFloat::getInf(llvm::APFloat::IEEEsingle()), type);
    Value negative = builder.create<arith::NegFOp>(loc, positive);
    auto infinite = [&](Value value) {
      Value pos = builder.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                                value, positive);
      Value neg = builder.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                                value, negative);
      return builder.create<arith::OrIOp>(loc, pos, neg);
    };
    Value one = builder.create<arith::ConstantIntOp>(loc, 1, 1);
    Value notInfinite =
        builder.create<arith::XOrIOp>(loc, infinite(quotient), one);
    Value valid =
        builder.create<arith::OrIOp>(loc, notInfinite, infinite(numerator));
    builder.create<cf::AssertOp>(loc, valid, "real division overflow");
    return quotient;
  }

  Value arithmetic(Location loc, Operator op, Value left, Value right) {
    if (left.getType().isF32()) {
      switch (op) {
      case Operator::Add:
        return builder.create<arith::AddFOp>(loc, left, right);
      case Operator::Subtract:
        return builder.create<arith::SubFOp>(loc, left, right);
      case Operator::Multiply:
        return builder.create<arith::MulFOp>(loc, left, right);
      case Operator::Divide:
        return divide(loc, left, right);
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
    case Operator::Divide:
      llvm_unreachable("integer division rejected by the checker");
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

  Value unary(Location loc, const ir::Unary &unary) {
    Value operand = get(unary.operand);
    if (unary.op == UnaryOperator::Not) {
      Value one = builder.create<arith::ConstantIntOp>(loc, 1, 1);
      return builder.create<arith::XOrIOp>(loc, operand, one);
    }
    if (operand.getType().isF32())
      return builder.create<arith::NegFOp>(loc, operand);
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
    return arithmetic(loc, Operator::Subtract, zero, operand);
  }

  Value comparison(Location loc, const ir::Compare &compare) {
    Value left = get(compare.left), right = get(compare.right);
    auto [integer, real] = predicates(compare.op);
    if (left.getType().isF32())
      return builder.create<arith::CmpFOp>(loc, real, left, right);
    return builder.create<arith::CmpIOp>(loc, integer, left, right);
  }

  Value conditional(Location loc, ir::Type resultType,
                    const ir::Conditional &conditional) {
    auto op = builder.create<scf::IfOp>(loc, TypeRange{type(resultType)},
                                        get(conditional.condition), true);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(op.thenBlock());
    Value thenResult = block(conditional.thenBranch);
    builder.create<scf::YieldOp>(loc, thenResult);
    builder.setInsertionPointToStart(op.elseBlock());
    Value elseResult = block(conditional.elseBranch);
    builder.create<scf::YieldOp>(loc, elseResult);
    return op.getResult(0);
  }

  Value load(Location loc, const ir::Load &load) {
    Value array = get(load.array);
    Type element = cast<MemRefType>(array.getType()).getElementType();
    return builder.create<LoadOp>(loc, element, array,
                                  origins.at(load.array.id), get(load.index));
  }

  Value call(Location loc, ir::Value result, const ir::Call &call) {
    SmallVector<Value> arguments;
    for (auto arg : call.arguments) {
      arguments.push_back(get(arg));
      if (arg.type.array)
        arguments.push_back(origins.at(arg.id));
    }
    auto op = builder.create<func::CallOp>(loc, "sisal_" + call.function,
                                           resultTypes(result.type), arguments);
    if (result.type.array)
      origins[result.id] = op.getResult(1);
    return op.getResult(0);
  }

  Value mathCall(Location loc, const ir::MathCall &call) {
    Value operand = get(call.operand);
    switch (call.function) {
    case ir::MathFunction::Exp:
      return builder.create<math::ExpOp>(loc, operand);
    case ir::MathFunction::Sqrt:
      return builder.create<math::SqrtOp>(loc, operand);
    }
    llvm_unreachable("unknown math function");
  }

  Value range(Location loc, ir::Value result, const ir::Range &range) {
    Value lower = get(range.lower), upper = get(range.upper);
    Type resultType = type(result.type);
    auto emitBody = [&](auto op) -> Value {
      OpBuilder::InsertionGuard guard(builder);
      auto *entry = builder.createBlock(&op.getBody());
      values[range.index.id] = entry->addArgument(builder.getI32Type(), loc);
      Value term = block(range.body);
      builder.create<YieldOp>(loc, term);
      return op->getResult(0);
    };
    switch (range.returns) {
    case LoopReturn::Array: {
      auto array = builder.create<ArrayOfOp>(
          loc, resultType, builder.getI32Type(), lower, upper);
      origins[result.id] = array.getOrigin();
      return emitBody(array);
    }
    case LoopReturn::Sum:
      return emitBody(
          builder.create<OrderedSumOp>(loc, resultType, lower, upper));
    case LoopReturn::Greatest:
      return emitBody(
          builder.create<OrderedGreatestOp>(loc, resultType, lower, upper));
    case LoopReturn::Least:
      return emitBody(
          builder.create<OrderedLeastOp>(loc, resultType, lower, upper));
    }
    llvm_unreachable("unknown loop return");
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
      else if (auto boolean = std::get_if<bool>(&inst.operation))
        result = builder.create<arith::ConstantIntOp>(loc, *boolean, 1);
      else if (auto prefix = std::get_if<ir::Unary>(&inst.operation))
        result = unary(loc, *prefix);
      else if (auto compare = std::get_if<ir::Compare>(&inst.operation))
        result = comparison(loc, *compare);
      else if (auto branch = std::get_if<std::unique_ptr<ir::Conditional>>(
                   &inst.operation))
        result = conditional(loc, inst.result.type, **branch);
      else if (auto binary = std::get_if<ir::Binary>(&inst.operation))
        result =
            arithmetic(loc, binary->op, get(binary->left), get(binary->right));
      else if (auto read = std::get_if<ir::Load>(&inst.operation))
        result = load(loc, *read);
      else if (auto invoke = std::get_if<ir::Call>(&inst.operation))
        result = call(loc, inst.result, *invoke);
      else if (auto intrinsic = std::get_if<ir::MathCall>(&inst.operation))
        result = mathCall(loc, *intrinsic);
      else
        result = range(loc, inst.result,
                       *std::get<std::unique_ptr<ir::Range>>(inst.operation));
      values[inst.result.id] = result;
    }
    // Array producers and calls each own one allocation. Aliases share the
    // original value ID and only the returned allocation escapes.
    for (const auto &inst : block.instructions)
      if (inst.result.type.array && inst.result.id != block.result.id)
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
