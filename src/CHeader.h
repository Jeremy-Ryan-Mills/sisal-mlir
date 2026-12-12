#pragma once

#include "IR.h"
#include <iosfwd>

namespace sisal {
/// Write declarations for a checked program's native 64-bit C ABI.
/// Output failures are reflected in the stream state.
void emitCHeader(const std::vector<ir::Function> &functions,
                 std::ostream &output);
} // namespace sisal
