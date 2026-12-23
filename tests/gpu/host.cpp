#include "Map.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

using sisal::vulkan::Kernel;
using sisal::vulkan::Map;

namespace {
void check(const std::vector<float> &output,
           const std::vector<float> &expected) {
  if (output.size() != expected.size())
    throw std::runtime_error("unexpected Vulkan output length");
  for (size_t i = 0; i < output.size(); ++i)
    if (std::memcmp(&output[i], &expected[i], sizeof(float)))
      throw std::runtime_error("Vulkan result differs at index " +
                               std::to_string(i));
}

template <typename Action> void expectInvalid(Action action) {
  try {
    action();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("expected invalid Vulkan map arguments to fail");
}

void checkTails(const Kernel &relu) {
  for (size_t n : {0, 1, 127, 128, 129, 1025}) {
    Map map(relu, n);
    if (!n)
      std::cout << "Vulkan device 0 is " << map.deviceName() << '\n';
    std::vector<std::vector<float>> inputs(1, std::vector<float>(n));
    std::vector<float> expected(n), output{1.0F};
    for (int sign : {-1, 1}) {
      for (size_t i = 0; i < n; ++i) {
        inputs[0][i] = sign * (static_cast<int>(i % 31) - 15.0F);
        expected[i] = std::max(0.0F, inputs[0][i]);
      }
      // Ensure a missing tail store cannot pass by leaving a zero behind.
      if (n)
        expected.back() = inputs[0].back() = sign + 3.0F;
      map.run(inputs, {}, output);
      check(output, expected);
      if (!n) {
        expectInvalid([&] { map.timeDispatchNs(inputs, {}, output); });
      } else if (map.deviceInfo().timestampValidBits) {
        inputs[0].back() = expected.back() = sign + 6.0F;
        if (map.timeDispatchNs(inputs, {}, output) < 0)
          throw std::runtime_error("negative Vulkan dispatch interval");
        check(output, expected);
      }
    }
  }
}

void checkArithmetic(const Kernel &scale, const Kernel &saxpy) {
  Map fused(scale, 3);
  std::vector<float> output;
  fused.run({{-2, 0, 3}}, {-2, 1}, output);
  check(output, {5, 1, 0});
  // A contracted multiply-add would produce a positive residual.
  constexpr float eps = std::numeric_limits<float>::epsilon();
  fused.run({{1 + eps, 0, -1}}, {1 + eps, -(1 + 2 * eps)}, output);
  check(output, {0, 0, 0});

  Map add(saxpy, 3);
  add.run({{-2, 4, 3}, {1, 2, -4}}, {0.5F}, output);
  check(output, {0, 4, -2.5F});
  expectInvalid([&] { add.run({{1, 2, 3}}, {1}, output); });
  expectInvalid([&] { add.run({{1, 2, 3}, {1, 2}}, {1}, output); });
  expectInvalid([&] { add.run({{1, 2, 3}, {1, 2, 3}}, {}, output); });
  expectInvalid([&] { Map tooLarge(saxpy, uint64_t{1} << 32); });
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr
        << "usage: sisal-vulkan-test relu.spv scale_bias_relu.spv saxpy.spv\n";
    return 1;
  }
  try {
    checkTails({argv[1], "sisal_relu_vector", 1, 0});
    checkArithmetic({argv[2], "sisal_scale_bias_relu", 1, 2},
                    {argv[3], "sisal_saxpy", 2, 1});
    std::cout << "Vulkan map tests passed.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
