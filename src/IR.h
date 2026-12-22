#pragma once

#include "AST.h"
#include <cstdint>

namespace sisal::ir {
struct Type {
  Scalar scalar;
  bool array = false;
  bool operator==(Type other) const {
    return scalar == other.scalar && array == other.array;
  }
  bool operator!=(Type other) const { return !(*this == other); }
  std::string str() const {
    std::string element = scalar == Scalar::Integer ? "integer"
                          : scalar == Scalar::Real  ? "real"
                                                    : "boolean";
    return array ? "array [" + element + "]" : element;
  }
};
struct Value {
  size_t id;
  Type type;
};
struct Binary {
  Operator op;
  Value left, right;
};
struct Unary {
  UnaryOperator op;
  Value operand;
};
struct Compare {
  Comparison op;
  Value left, right;
};
struct Load {
  Value array, index;
};
struct Call {
  std::string function;
  std::vector<Value> arguments;
};
enum class MathFunction { Exp, Sqrt };
struct MathCall {
  MathFunction function;
  Value operand;
};
struct Range;
struct Conditional;
struct Instruction {
  Value result;
  size_t start;
  std::variant<int32_t, float, bool, Binary, Unary, Compare, Load, Call,
               MathCall, std::unique_ptr<Range>, std::unique_ptr<Conditional>>
      operation;
};
struct Block {
  std::vector<Instruction> instructions;
  Value result;
};
struct Range {
  Value index, lower, upper;
  LoopReturn returns;
  Block body;
};
struct Conditional {
  Value condition;
  Block thenBranch, elseBranch;
};
struct Function {
  std::string name;
  size_t start;
  std::vector<Value> parameters;
  Block body;
};
} // namespace sisal::ir
