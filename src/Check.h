#pragma once

#include "IR.h"

namespace sisal {
// Resolve names and types into SSA values. Throws Diagnostic for invalid input.
std::vector<ir::Function> check(const Program &program);
} // namespace sisal
