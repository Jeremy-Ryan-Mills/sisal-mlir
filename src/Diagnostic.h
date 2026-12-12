#pragma once

#include <stdexcept>
#include <string>

namespace sisal {
class Diagnostic : public std::runtime_error {
public:
  Diagnostic(size_t start, const std::string &message)
      : std::runtime_error(message), start(start) {}
  size_t start;
};
} // namespace sisal
