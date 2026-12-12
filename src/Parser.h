#pragma once

#include "AST.h"
#include <string_view>

namespace sisal {
// Parse the supported SISAL subset. Throws Diagnostic at the first invalid
// token.
Program parse(std::string_view source);
} // namespace sisal
