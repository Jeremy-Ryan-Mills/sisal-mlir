#include "Map.h"
#include <charconv>
#include <chrono>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
using sisal::vulkan::Device;
using sisal::vulkan::Kernel;
using sisal::vulkan::Map;
using Vectors = std::vector<std::vector<float>>;
using Trial = std::function<double()>;
constexpr int warmups = 3;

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

struct Workload {
  Vectors inputs;
  std::vector<float> scalars, expected, output;

  void check(const char *path) const {
    if (output.size() != expected.size() ||
        std::memcmp(output.data(), expected.data(),
                    expected.size() * sizeof(float)))
      throw std::runtime_error(std::string(path) +
                               " output disagrees with the f32 reference");
  }
};

Workload readWorkload(const Kernel &kernel, uint32_t length) {
  Workload workload;
  for (uint32_t i = 0; i < kernel.inputs; ++i)
    workload.inputs.push_back(readFloats(length));
  workload.scalars = readFloats(kernel.scalars);
  workload.expected = readFloats(length);
  if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad())
    throw std::runtime_error("unexpected trailing benchmark input");
  return workload;
}

template <typename Call> double hostTimeNs(uint32_t iterations, Call call) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  for (uint32_t i = 0; i < iterations; ++i)
    call();
  std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
  return elapsed.count() / iterations;
}

struct Split {
  Kernel first, second;
};

// The staged baseline passes the intermediate through host memory. Both
// calls reuse their own pipelines and the same intermediate vector.
struct StagedMaps {
  StagedMaps(const Device &device, const Split &split, uint32_t length,
             const std::vector<float> &scalars)
      : first(device, {split.first}, length),
        second(device, {split.second}, length),
        firstScalars(scalars.begin(), scalars.begin() + split.first.scalars),
        secondScalars(scalars.begin() + split.first.scalars, scalars.end()) {}

  void run(const Vectors &inputs, std::vector<float> &output) {
    first.run(inputs, firstScalars, intermediate.front());
    second.run(intermediate, secondScalars, output);
  }

  Map first, second;
  std::vector<float> firstScalars, secondScalars;
  Vectors intermediate{1};
};

void addMapTrials(std::vector<Trial> &trials, Map &map, const char *path,
                  Workload &workload, uint32_t iterations) {
  auto roundTrip = [&map, &workload] {
    map.run(workload.inputs, workload.scalars, workload.output);
  };
  auto dispatchNs = [&map, &workload] {
    return map.timeDispatchNs(workload.inputs, workload.scalars,
                              workload.output);
  };
  auto resident = [&map] { map.dispatch(); };
  map.upload(workload.inputs, workload.scalars);
  resident();
  map.download(workload.output);
  workload.check(path);
  roundTrip();
  workload.check(path);
  dispatchNs();
  workload.check(path);
  for (int i = 0; i < warmups; ++i) {
    roundTrip();
    dispatchNs();
    resident();
  }

  // Every path leaves the same inputs resident. Keep the column order in
  // sync with the Python driver even when sampling in reverse.
  trials.emplace_back([=] { return hostTimeNs(iterations, roundTrip); });
  trials.emplace_back([=] {
    double elapsed = 0;
    for (uint32_t i = 0; i < iterations; ++i)
      elapsed += dispatchNs();
    return elapsed / iterations;
  });
  trials.emplace_back([=] { return hostTimeNs(iterations, resident); });
}

void sample(const std::vector<Trial> &trials, uint32_t samples) {
  std::vector<double> times(trials.size());
  for (uint32_t i = 0; i < samples; ++i) {
    for (size_t j = 0; j < trials.size(); ++j) {
      size_t index = i % 2 == 0 ? j : trials.size() - 1 - j;
      times[index] = trials[index]();
    }
    for (size_t j = 0; j < times.size(); ++j)
      std::cout << (j ? " " : "") << times[j];
    std::cout << '\n';
  }
}

void benchmark(const Kernel &kernel, const std::optional<Split> &split,
               uint32_t deviceIndex, uint32_t length, uint32_t samples,
               uint32_t iterations) {
  if (!length || !samples || !iterations)
    throw std::invalid_argument(
        "length, samples and iterations must be positive");
  Device device(deviceIndex);
  Map fused(device, {kernel}, length);
  auto workload = readWorkload(kernel, length);
  std::optional<Map> chain;
  std::optional<StagedMaps> staged;
  std::vector<Trial> trials;
  addMapTrials(trials, fused, "single shader", workload, iterations);
  if (split) {
    chain.emplace(device, std::vector<Kernel>{split->first, split->second},
                  length);
    addMapTrials(trials, *chain, "device chain", workload, iterations);
    staged.emplace(device, *split, length, workload.scalars);
    auto roundTrip = [&staged, &workload] {
      staged->run(workload.inputs, workload.output);
    };
    roundTrip();
    workload.check("host staging");
    for (int i = 0; i < warmups; ++i)
      roundTrip();
    trials.emplace_back([=] { return hostTimeNs(iterations, roundTrip); });
  }

  // The Python driver reads a device name, properties, then one row per sample.
  auto info = fused.deviceInfo();
  std::cout << std::setprecision(17) << info.name << '\n'
            << info.type << ' ' << info.vendorID << ' ' << info.deviceID << ' '
            << info.apiVersion << ' ' << info.driverVersion << ' '
            << info.timestampValidBits << ' ' << info.timestampPeriodNs << '\n';
  sample(trials, samples);
  fused.download(workload.output);
  workload.check("single shader");
  if (chain) {
    chain->download(workload.output);
    workload.check("device chain");
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 9 && argc != 15) {
    std::cerr << "usage: sisal-vulkan-bench shader entry inputs scalars device "
                 "length samples iterations [shader1 entry1 scalars1 shader2 "
                 "entry2 scalars2] < vectors-scalars-reference.f32\n";
    return 1;
  }
  try {
    Kernel kernel{argv[1], argv[2], number(argv[3], "input count"),
                  number(argv[4], "scalar count")};
    std::optional<Split> split;
    if (argc == 15) {
      split = Split{
          {argv[9], argv[10], kernel.inputs,
           number(argv[11], "first scalar count")},
          {argv[12], argv[13], 1, number(argv[14], "second scalar count")}};
      if (uint64_t{split->first.scalars} + split->second.scalars !=
          kernel.scalars)
        throw std::invalid_argument(
            "stage scalar counts must match the fused kernel");
    }
    benchmark(kernel, split, number(argv[5], "device index"),
              number(argv[6], "length"), number(argv[7], "samples"),
              number(argv[8], "iterations"));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
