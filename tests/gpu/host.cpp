#include "Map.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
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

template <typename Exception = std::invalid_argument, typename Action>
void expectFailure(Action action) {
  try {
    action();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error("expected Vulkan map operation to fail");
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
        expectFailure([&] { map.timeDispatchNs(inputs, {}, output); });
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
  expectFailure([&] { add.run({{1, 2, 3}}, {1}, output); });
  expectFailure([&] { add.run({{1, 2, 3}, {1, 2}}, {1}, output); });
  expectFailure([&] { add.run({{1, 2, 3}, {1, 2, 3}}, {}, output); });
  expectFailure([&] { Map tooLarge(saxpy, uint64_t{1} << 32); });
}

void checkResident(const Kernel &saxpy) {
  Map map(saxpy, 3);
  std::vector<float> output{9};
  expectFailure<std::logic_error>([&] { map.dispatch(); });
  expectFailure<std::logic_error>([&] { map.download(output); });
  check(output, {9});

  std::vector<std::vector<float>> inputs{{-2, 4, 3}, {1, 2, -4}};
  map.upload(inputs, {0.5F});
  inputs[0][0] = 2;
  expectFailure<std::logic_error>([&] { map.download(output); });
  map.dispatch();
  map.dispatch();
  map.download(output);
  check(output, {0, 4, -2.5F});
  output.clear();
  expectFailure([&] { map.upload(inputs, {}); });
  expectFailure([&] { map.upload({{1, 2, 3}, {1}}, {1}); });
  map.download(output);
  check(output, {0, 4, -2.5F});

  map.upload(inputs, {-1});
  expectFailure<std::logic_error>([&] { map.download(output); });
  map.dispatch();
  map.download(output);
  check(output, {-1, -2, -7});
  map.run(inputs, {2}, output);
  map.dispatch();
  map.download(output);
  check(output, {5, 10, 2});

  Map empty(saxpy, 0);
  empty.upload({{}, {}}, {2});
  empty.dispatch();
  empty.download(output);
  check(output, {});
}

void checkChains(const Kernel &relu, const Kernel &scale, const Kernel &saxpy) {
  std::vector<float> output;
  std::vector<std::vector<float>> inputs{{-2, 4, 3}, {1, 2, -4}};
  Map pair({saxpy, scale}, 3);
  pair.run(inputs, {0.5F, -2, 1}, output);
  check(output, {1, 0, 6});
  if (pair.deviceInfo().timestampValidBits) {
    pair.timeDispatchNs(inputs, {-1, 2, 1}, output);
    check(output, {7, 0, 0});
  }
  expectFailure([&] { pair.upload(inputs, {1}); });
  expectFailure([&] { pair.upload({inputs[0]}, {1, 2, 3}); });

  // The final SAXPY consumes the intermediate and a third host vector.
  for (size_t length : {0, 127, 128, 129, 1025}) {
    Map chain({saxpy, scale, saxpy}, length);
    std::vector<std::vector<float>> vectors(3, std::vector<float>(length));
    std::vector<float> expected(length);
    for (size_t i = 0; i < length; ++i) {
      vectors[0][i] = static_cast<int>(i % 13) - 6;
      vectors[1][i] = static_cast<int>(i % 7) - 4;
      vectors[2][i] = static_cast<int>(i % 5) + 1;
      float sum = 0.5F * vectors[0][i] + vectors[1][i];
      expected[i] = 3 * std::max(0.0F, 1 - 2 * sum) + vectors[2][i];
    }
    chain.upload(vectors, {0.5F, -2, 1, 3});
    chain.dispatch();
    chain.dispatch();
    chain.download(output);
    check(output, expected);
  }

  Map four({relu, scale, relu, scale}, 3);
  four.run({{-3, 1, 2}}, {2, -1, -1, 4}, output);
  check(output, {4, 3, 1});
  expectFailure([&] { Map invalid(std::vector<Kernel>{}, 3); });
  expectFailure([&] { Map invalid({relu, Kernel{"", "bad", 0, 0}}, 3); });
  expectFailure(
      [&] { Map invalid({relu, Kernel{"", "bad", 1, UINT32_MAX}}, 3); });
  expectFailure<std::runtime_error>(
      [&] { Map missing({relu, Kernel{"", "bad", 1, 0}}, 3); });
}

void checkSharedDevice(const Kernel &relu, const Kernel &saxpy) {
  std::optional<Map> chain;
  std::vector<float> output;
  {
    sisal::vulkan::Device device;
    Map single(device, {relu}, 3);
    single.upload({{8, -3, 1}}, {});
    expectFailure<std::runtime_error>(
        [&] { Map missing(device, {Kernel{"", "bad", 1, 0}}, 3); });
    chain.emplace(device, std::vector<Kernel>{saxpy, relu}, 3);
    chain->upload({{-2, 4, 3}, {2, 2, -4}}, {0.5F});
    single.dispatch();
    chain->dispatch();
    single.download(output);
    check(output, {8, 0, 1});
  }
  // The remaining map keeps the device and its own snapshot alive.
  chain->download(output);
  check(output, {1, 4, 0});
  chain->dispatch();
  chain->download(output);
  check(output, {1, 4, 0});
}

void checkLeakyRelu(const Kernel &leaky) {
  Map map(leaky, 5);
  std::vector<float> output;
  map.run({{-8, -1, 0, 1, 8}}, {0.125F}, output);
  check(output, {-1, -0.125F, 0, 1, 8});
  map.run({{8, 1, 0, -1, -8}}, {0.25F}, output);
  check(output, {8, 1, 0, -0.25F, -2});
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: sisal-vulkan-test relu.spv scale_bias_relu.spv "
                 "saxpy.spv leaky_relu.spv\n";
    return 1;
  }
  try {
    Kernel relu{argv[1], "sisal_relu_vector", 1, 0};
    Kernel scale{argv[2], "sisal_scale_bias_relu", 1, 2};
    Kernel saxpy{argv[3], "sisal_saxpy", 2, 1};
    checkTails(relu);
    checkArithmetic(scale, saxpy);
    checkResident(saxpy);
    checkChains(relu, scale, saxpy);
    checkSharedDevice(relu, saxpy);
    checkLeakyRelu({argv[4], "sisal_leaky_relu", 1, 1});
    std::cout << "Vulkan map tests passed.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
