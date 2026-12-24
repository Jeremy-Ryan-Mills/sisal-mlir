#include "Map.h"
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
uint32_t number(std::string_view value, const char *name) {
  uint32_t result;
  auto end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end)
    throw std::invalid_argument(std::string("invalid ") + name);
  return result;
}

std::vector<float> readFloats(uint32_t length) {
  std::vector<float> values(length);
  if (length && !std::cin.read(reinterpret_cast<char *>(values.data()),
                               values.size() * sizeof(float)))
    throw std::runtime_error("incomplete f32 benchmark input");
  return values;
}

void check(const std::vector<float> &output,
           const std::vector<float> &expected) {
  if (output.size() != expected.size() ||
      std::memcmp(output.data(), expected.data(),
                  expected.size() * sizeof(float)))
    throw std::runtime_error("Vulkan output disagrees with the f32 reference");
}

template <typename Call> double hostTimeNs(uint32_t iterations, Call call) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  for (uint32_t i = 0; i < iterations; ++i)
    call();
  std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
  return elapsed.count() / iterations;
}

void benchmark(const sisal::vulkan::Kernel &kernel, uint32_t deviceIndex,
               uint32_t length, uint32_t samples, uint32_t iterations) {
  if (!length || !samples || !iterations)
    throw std::invalid_argument(
        "length, samples and iterations must be positive");
  sisal::vulkan::Map map(kernel, length, deviceIndex);
  std::vector<std::vector<float>> inputs;
  for (uint32_t i = 0; i < kernel.inputs; ++i)
    inputs.push_back(readFloats(length));
  auto scalars = readFloats(kernel.scalars);
  auto expected = readFloats(length);
  if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad())
    throw std::runtime_error("unexpected trailing benchmark input");

  std::vector<float> output;
  map.upload(inputs, scalars);
  map.dispatch();
  map.download(output);
  check(output, expected);
  map.run(inputs, scalars, output);
  check(output, expected);
  map.timeDispatchNs(inputs, scalars, output);
  check(output, expected);
  for (int i = 0; i < 3; ++i) {
    map.run(inputs, scalars, output);
    map.timeDispatchNs(inputs, scalars, output);
    map.dispatch();
  }

  // The Python driver reads a device name, properties, then one row per sample.
  auto info = map.deviceInfo();
  std::cout << std::setprecision(17) << info.name << '\n'
            << info.type << ' ' << info.vendorID << ' ' << info.deviceID << ' '
            << info.apiVersion << ' ' << info.driverVersion << ' '
            << info.timestampValidBits << ' ' << info.timestampPeriodNs << '\n';
  auto roundTripNs = [&] {
    return hostTimeNs(iterations, [&] { map.run(inputs, scalars, output); });
  };
  auto residentNs = [&] {
    // All three paths leave identical inputs on the device.
    return hostTimeNs(iterations, [&] { map.dispatch(); });
  };
  auto dispatchNs = [&] {
    double elapsed = 0;
    for (uint32_t i = 0; i < iterations; ++i)
      elapsed += map.timeDispatchNs(inputs, scalars, output);
    return elapsed / iterations;
  };
  for (uint32_t sample = 0; sample < samples; ++sample) {
    double host, dispatch, resident;
    if (sample % 2 == 0) {
      host = roundTripNs();
      dispatch = dispatchNs();
      resident = residentNs();
    } else {
      resident = residentNs();
      dispatch = dispatchNs();
      host = roundTripNs();
    }
    std::cout << host << ' ' << dispatch << ' ' << resident << '\n';
  }
  map.download(output);
  check(output, expected);
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 9) {
    std::cerr << "usage: sisal-vulkan-bench shader entry inputs scalars device "
                 "length samples iterations < vectors-scalars-reference.f32\n";
    return 1;
  }
  try {
    sisal::vulkan::Kernel kernel{argv[1], argv[2],
                                 number(argv[3], "input count"),
                                 number(argv[4], "scalar count")};
    benchmark(kernel, number(argv[5], "device index"),
              number(argv[6], "length"), number(argv[7], "samples"),
              number(argv[8], "iterations"));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
