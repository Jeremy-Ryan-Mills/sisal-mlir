#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace sisal {
struct Name {
  std::string text;
  size_t start;
};
enum class Scalar { Integer, Real };
struct TypeSpec {
  size_t start;
  std::variant<Scalar, Name, std::unique_ptr<TypeSpec>> kind;
};
enum class Operator { Add, Subtract, Multiply };
struct Expr;
using ExprPtr = std::unique_ptr<Expr>;
struct Number {
  std::string digits;
  Scalar scalar;
  bool negative;
};
struct Index {
  Name array;
  ExprPtr index;
};
struct Binary {
  ExprPtr left;
  Operator op;
  ExprPtr right;
};
struct Binding {
  Name name;
  ExprPtr value;
};
struct Let {
  std::vector<Binding> bindings;
  ExprPtr body;
};
enum class LoopReturn { Sum, Array };
struct For {
  Name index;
  ExprPtr lower, upper;
  std::vector<Binding> bindings;
  LoopReturn returns;
  ExprPtr term;
};
struct Expr {
  size_t start;
  std::variant<Number, Name, Index, Binary, Let, For> kind;
};
struct ParameterGroup {
  std::vector<Name> names;
  TypeSpec type;
};
struct Function {
  Name name;
  std::vector<ParameterGroup> parameters;
  TypeSpec result;
  ExprPtr body;
};
struct Program {
  std::vector<std::pair<Name, TypeSpec>> aliases;
  std::vector<Function> functions;
};
} // namespace sisal
