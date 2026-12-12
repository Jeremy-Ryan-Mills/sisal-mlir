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
    std::string element = scalar == Scalar::Integer ? "integer" : "real";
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
struct Load {
  Value array, index;
};
struct Call {
  std::string function;
  std::vector<Value> arguments;
};
struct Range;
struct Instruction {
  Value result;
  size_t start;
  std::variant<int32_t, float, Binary, Load, Call, std::unique_ptr<Range>>
      operation;
};
struct Block {
  std::vector<Instruction> instructions;
  Value result;
};
struct Range {
  Value index, lower, upper;
  Block body;
};
struct Function {
  std::string name;
  size_t start;
  std::vector<Value> parameters;
  Block body;
};
} // namespace sisal::ir
