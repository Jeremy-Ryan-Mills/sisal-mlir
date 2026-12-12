#include "Check.h"
#include "Diagnostic.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"
#include <charconv>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace sisal {
namespace {
template <class T> using Names = std::unordered_map<std::string, T>;
constexpr ir::Type integer{Scalar::Integer};

template <class T> void declare(Names<T> &names, const Name &name, T value) {
  if (!names.emplace(name.text, std::move(value)).second)
    throw Diagnostic(name.start, "duplicate definition of '" + name.text + "'");
}

ir::Type resolve(const TypeSpec &spec, const Names<ir::Type> &aliases) {
  if (auto scalar = std::get_if<Scalar>(&spec.kind))
    return {*scalar};
  if (auto name = std::get_if<Name>(&spec.kind)) {
    auto found = aliases.find(name->text);
    if (found == aliases.end())
      throw Diagnostic(name->start, "unknown type '" + name->text + "'");
    return found->second;
  }
  auto element =
      resolve(*std::get<std::unique_ptr<TypeSpec>>(spec.kind), aliases);
  if (element.array)
    throw Diagnostic(spec.start, "this subset supports rank-one arrays");
  return {element.scalar, true};
}

class Checker {
public:
  ir::Function function(const Function &fn, const Names<ir::Type> &aliases) {
    scopes.emplace_back();
    std::vector<ir::Value> parameters;
    for (const auto &group : fn.parameters) {
      auto type = resolve(group.type, aliases);
      for (const auto &name : group.names) {
        auto param = value(type);
        declare(scopes.back(), name, std::optional<ir::Value>{param});
        parameters.push_back(param);
      }
    }
    auto type = resolve(fn.result, aliases);
    if (type.array)
      throw Diagnostic(fn.name.start,
                       "this subset supports scalar function results");
    std::vector<ir::Instruction> instructions;
    auto result = expect(*fn.body, instructions, type, "function result");
    return {fn.name.text,
            fn.name.start,
            std::move(parameters),
            {std::move(instructions), result}};
  }

private:
  size_t nextId = 0;
  std::vector<Names<std::optional<ir::Value>>> scopes;
  ir::Value value(ir::Type type) { return {nextId++, type}; }
  ir::Value lookup(const Name &name) const {
    for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope) {
      auto found = scope->find(name.text);
      if (found == scope->end())
        continue;
      if (!found->second)
        throw Diagnostic(name.start,
                         "'" + name.text + "' used before its definition");
      return *found->second;
    }
    throw Diagnostic(name.start, "unknown value '" + name.text + "'");
  }
  ir::Value expect(const Expr &expr, std::vector<ir::Instruction> &block,
                   ir::Type type, const std::string &context) {
    auto result = expression(expr, block);
    if (result.type != type)
      throw Diagnostic(expr.start, context + " requires " + type.str() +
                                       ", found " + result.type.str());
    return result;
  }
  ir::Value expression(const Expr &expr, std::vector<ir::Instruction> &block) {
    ir::Type type = integer;
    decltype(ir::Instruction::operation) operation;
    if (auto number = std::get_if<Number>(&expr.kind)) {
      type = {number->scalar};
      if (number->scalar == Scalar::Integer) {
        int64_t magnitude;
        auto parsed = std::from_chars(
            number->digits.data(),
            number->digits.data() + number->digits.size(), magnitude);
        if (parsed.ec != std::errc{} ||
            magnitude >
                (number->negative ? int64_t{2147483648} : int64_t{2147483647}))
          throw Diagnostic(expr.start,
                           "integer literal is outside the i32 range");
        operation =
            static_cast<int32_t>(number->negative ? -magnitude : magnitude);
      } else {
        // APFloat gives locale-independent f32 rounding, including underflow to
        // zero.
        llvm::APFloat numberValue(llvm::APFloat::IEEEsingle());
        auto status = numberValue.convertFromString(
            number->digits, llvm::APFloat::rmNearestTiesToEven);
        if (!status) {
          llvm::consumeError(status.takeError());
          throw Diagnostic(expr.start, "invalid real literal");
        }
        if (!numberValue.isFinite())
          throw Diagnostic(expr.start,
                           "real literal is outside the finite f32 range");
        if (number->negative)
          numberValue.changeSign();
        operation = numberValue.convertToFloat();
      }
    } else if (auto name = std::get_if<Name>(&expr.kind)) {
      return lookup(*name);
    } else if (auto index = std::get_if<Index>(&expr.kind)) {
      auto array = lookup(index->array);
      if (!array.type.array)
        throw Diagnostic(index->array.start,
                         "'" + index->array.text + "' is not an array");
      auto offset = expect(*index->index, block, integer, "array index");
      type = {array.type.scalar};
      operation = ir::Load{array, offset};
    } else if (auto binary = std::get_if<Binary>(&expr.kind)) {
      auto left = expression(*binary->left, block);
      std::string op = binary->op == Operator::Add        ? "+"
                       : binary->op == Operator::Subtract ? "-"
                                                          : "*";
      if (left.type.array)
        throw Diagnostic(binary->left->start,
                         "operator '" + op + "' requires scalar operands");
      auto right = expect(*binary->right, block, left.type, op);
      type = left.type;
      operation = ir::Binary{binary->op, left, right};
    } else if (auto let = std::get_if<Let>(&expr.kind)) {
      Names<std::optional<ir::Value>> locals;
      // Let bindings shadow the outer scope even before their initializer.
      for (const auto &binding : let->bindings)
        declare(locals, binding.name, std::optional<ir::Value>{});
      scopes.push_back(std::move(locals));
      for (const auto &binding : let->bindings) {
        auto result = expression(*binding.value, block);
        scopes.back().at(binding.name.text) = result;
      }
      auto result = expression(*let->body, block);
      scopes.pop_back();
      return result;
    } else {
      const auto &loop = std::get<For>(expr.kind);
      auto lower = expect(*loop.lower, block, integer, "lower bound");
      auto upper = expect(*loop.upper, block, integer, "upper bound");
      auto index = value(integer);
      scopes.emplace_back();
      declare(scopes.back(), loop.index, std::optional<ir::Value>{index});
      std::vector<ir::Instruction> body;
      for (const auto &binding : loop.bindings) {
        auto result = expression(*binding.value, body);
        declare(scopes.back(), binding.name, std::optional<ir::Value>{result});
      }
      auto term = expression(*loop.term, body);
      scopes.pop_back();
      if (term.type.array)
        throw Diagnostic(
            loop.term->start,
            loop.returns == LoopReturn::Sum
                ? "sum requires a scalar term"
                : "array of requires a scalar element in this rank-one subset");
      type = {term.type.scalar, loop.returns == LoopReturn::Array};
      operation = std::make_unique<ir::Range>(
          ir::Range{index, lower, upper, {std::move(body), term}});
    }
    auto result = value(type);
    block.push_back({result, expr.start, std::move(operation)});
    return result;
  }
};
} // namespace

std::vector<ir::Function> check(const Program &program) {
  Names<ir::Type> aliases;
  for (const auto &[name, spec] : program.aliases)
    declare(aliases, name, resolve(spec, aliases));
  std::unordered_set<std::string> names;
  std::vector<ir::Function> functions;
  for (const auto &fn : program.functions) {
    if (!names.insert(fn.name.text).second)
      throw Diagnostic(fn.name.start,
                       "duplicate function '" + fn.name.text + "'");
    functions.push_back(Checker().function(fn, aliases));
  }
  return functions;
}
} // namespace sisal
