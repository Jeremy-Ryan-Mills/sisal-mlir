#include "Check.h"
#include "Diagnostic.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include <charconv>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace sisal {
namespace {
template <class T> using Names = std::unordered_map<std::string, T>;
constexpr ir::Type integer{Scalar::Integer};

const char *spelling(Operator op) {
  switch (op) {
  case Operator::Add:
    return "+";
  case Operator::Subtract:
    return "-";
  case Operator::Multiply:
    return "*";
  case Operator::Divide:
    return "/";
  }
  llvm_unreachable("unknown arithmetic operator");
}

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
  if (element.scalar == Scalar::Boolean)
    throw Diagnostic(spec.start, "this subset supports numeric array elements");
  return {element.scalar, true};
}

struct Signature {
  std::vector<ir::Type> parameters;
  ir::Type result;
};

std::optional<ir::MathFunction> mathFunction(std::string_view name) {
  if (name == "exp")
    return ir::MathFunction::Exp;
  if (name == "sqrt")
    return ir::MathFunction::Sqrt;
  return std::nullopt;
}

Signature resolveSignature(const FunctionHeader &header,
                           const Names<ir::Type> &aliases) {
  std::vector<ir::Type> parameters;
  Names<ir::Type> names;
  for (const auto &group : header.parameters) {
    auto type = resolve(group.type, aliases);
    for (const auto &name : group.names) {
      declare(names, name, type);
      parameters.push_back(type);
    }
  }
  return {std::move(parameters), resolve(header.result, aliases)};
}

class Checker {
public:
  explicit Checker(const Names<Signature> &functions) : functions(functions) {}

  ir::Function function(const Function &fn) {
    const auto &header = fn.header;
    const auto &signature = functions.at(header.name.text);
    scopes.emplace_back();
    std::vector<ir::Value> parameters;
    for (const auto &group : header.parameters) {
      for (const auto &name : group.names) {
        auto param = value(signature.parameters.at(parameters.size()));
        scopes.back().emplace(name.text, param);
        parameters.push_back(param);
      }
    }
    std::vector<ir::Instruction> instructions;
    auto result =
        expect(*fn.body, instructions, signature.result, "function result");
    return {header.name.text,
            header.name.start,
            std::move(parameters),
            {std::move(instructions), result}};
  }

private:
  const Names<Signature> &functions;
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
    } else if (auto boolean = std::get_if<bool>(&expr.kind)) {
      type = {Scalar::Boolean};
      operation = *boolean;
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
    } else if (auto call = std::get_if<Call>(&expr.kind)) {
      auto found = functions.find(call->function.text);
      // A visible function definition or forward declaration takes precedence.
      auto intrinsic = found == functions.end()
                           ? mathFunction(call->function.text)
                           : std::nullopt;
      if (found == functions.end() && !intrinsic)
        throw Diagnostic(
            call->function.start,
            "unknown function '" + call->function.text +
                "'; define it before use or add a forward declaration");
      static const Signature mathSignature{{{Scalar::Real}}, {Scalar::Real}};
      const auto &signature = intrinsic ? mathSignature : found->second;
      if (call->arguments.size() != signature.parameters.size())
        throw Diagnostic(call->function.start,
                         "function '" + call->function.text + "' expects " +
                             std::to_string(signature.parameters.size()) +
                             " arguments, found " +
                             std::to_string(call->arguments.size()));
      std::vector<ir::Value> arguments;
      for (size_t i = 0; i < call->arguments.size(); ++i)
        arguments.push_back(expect(*call->arguments[i], block,
                                   signature.parameters[i],
                                   "argument " + std::to_string(i + 1) +
                                       " to '" + call->function.text + "'"));
      type = signature.result;
      if (intrinsic)
        operation = ir::MathCall{*intrinsic, arguments.front()};
      else
        operation = ir::Call{call->function.text, std::move(arguments)};
    } else if (auto unary = std::get_if<Unary>(&expr.kind)) {
      auto operand = expression(*unary->operand, block);
      if (unary->op == UnaryOperator::Not) {
        if (operand.type != ir::Type{Scalar::Boolean})
          throw Diagnostic(expr.start, "operator '~' requires boolean, found " +
                                           operand.type.str());
      } else if (operand.type.array || operand.type.scalar == Scalar::Boolean) {
        throw Diagnostic(expr.start,
                         "unary '-' requires a numeric scalar, found " +
                             operand.type.str());
      }
      type = operand.type;
      operation = ir::Unary{unary->op, operand};
    } else if (auto compare = std::get_if<Compare>(&expr.kind)) {
      auto left = expression(*compare->left, block);
      if (left.type.array)
        throw Diagnostic(compare->left->start,
                         "comparison requires scalar operands");
      if (left.type.scalar == Scalar::Boolean &&
          compare->op != Comparison::Equal &&
          compare->op != Comparison::NotEqual)
        throw Diagnostic(expr.start,
                         "ordered comparison requires numeric operands");
      auto right = expect(*compare->right, block, left.type, "comparison");
      type = {Scalar::Boolean};
      operation = ir::Compare{compare->op, left, right};
    } else if (auto conditional = std::get_if<Conditional>(&expr.kind)) {
      auto condition = expect(*conditional->condition, block, {Scalar::Boolean},
                              "if condition");
      std::vector<ir::Instruction> thenInstructions, elseInstructions;
      auto thenResult = expression(*conditional->thenBranch, thenInstructions);
      if (thenResult.type.array)
        throw Diagnostic(expr.start,
                         "this subset supports scalar conditional results");
      auto elseResult = expect(*conditional->elseBranch, elseInstructions,
                               thenResult.type, "else branch");
      type = thenResult.type;
      operation = std::make_unique<ir::Conditional>(
          ir::Conditional{condition,
                          {std::move(thenInstructions), thenResult},
                          {std::move(elseInstructions), elseResult}});
    } else if (auto binary = std::get_if<Binary>(&expr.kind)) {
      auto left = expression(*binary->left, block);
      std::string op = spelling(binary->op);
      if (left.type.array)
        throw Diagnostic(binary->left->start,
                         "operator '" + op + "' requires scalar operands");
      if (left.type.scalar == Scalar::Boolean)
        throw Diagnostic(expr.start,
                         "operator '" + op + "' requires numeric operands");
      if (binary->op == Operator::Divide && left.type == integer)
        throw Diagnostic(binary->left->start,
                         "this subset supports '/' only for real operands");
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
      if (loop.returns == LoopReturn::Array) {
        if (term.type.array)
          throw Diagnostic(
              loop.term->start,
              "array of requires a scalar element in this rank-one subset");
        if (term.type.scalar == Scalar::Boolean)
          throw Diagnostic(loop.term->start,
                           "this subset supports numeric array elements");
      } else {
        std::string reduction = loop.returns == LoopReturn::Sum ? "sum"
                                : loop.returns == LoopReturn::Greatest
                                    ? "greatest"
                                    : "least";
        if (term.type.array)
          throw Diagnostic(loop.term->start,
                           reduction + " requires a scalar term");
        if (term.type.scalar == Scalar::Boolean)
          throw Diagnostic(loop.term->start,
                           reduction + " requires a numeric term");
      }
      type = {term.type.scalar, loop.returns == LoopReturn::Array};
      operation = std::make_unique<ir::Range>(ir::Range{
          index, lower, upper, loop.returns, {std::move(body), term}});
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
  Names<Signature> signatures;
  for (const auto &header : program.forwards) {
    auto signature = resolveSignature(header, aliases);
    if (!signatures.emplace(header.name.text, std::move(signature)).second)
      throw Diagnostic(header.name.start, "duplicate forward declaration of '" +
                                              header.name.text + "'");
  }
  std::unordered_set<std::string> definitions;
  std::vector<ir::Function> functions;
  for (const auto &fn : program.functions) {
    const auto &name = fn.header.name;
    if (!definitions.insert(name.text).second)
      throw Diagnostic(name.start, "duplicate function '" + name.text + "'");
    auto signature = resolveSignature(fn.header, aliases);
    auto [entry, inserted] = signatures.emplace(name.text, signature);
    if (!inserted && (entry->second.parameters != signature.parameters ||
                      entry->second.result != signature.result))
      throw Diagnostic(name.start,
                       "definition of '" + name.text +
                           "' does not match its forward declaration");
    functions.push_back(Checker(signatures).function(fn));
  }
  for (const auto &header : program.forwards)
    if (!definitions.count(header.name.text))
      throw Diagnostic(header.name.start, "forward function '" +
                                              header.name.text +
                                              "' has no definition");
  return functions;
}
} // namespace sisal
