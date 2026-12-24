#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sisal::vulkan {
// A trusted --emit-spirv shader and its SISAL argument counts, excluding
// the final range bounds. The caller supplies the matching entry point.
struct Kernel {
  std::string path, entry;
  uint32_t inputs, scalars;
};

struct DeviceInfo {
  std::string name, type;
  uint32_t vendorID, deviceID, apiVersion, driverVersion;
  uint32_t timestampValidBits;
  float timestampPeriodNs;
};

// Reuse one compute pipeline and its buffers for a fixed map length. Calls
// are synchronous. Invalid arguments and Vulkan failures throw exceptions.
class Map {
public:
  Map(const Kernel &kernel, size_t length, uint32_t deviceIndex = 0);
  ~Map();
  Map(const Map &) = delete;
  Map &operator=(const Map &) = delete;

  // Inputs must be prevalidated contiguous slices of exactly length elements.
  // An empty map clears the output without dispatching.
  void run(const std::vector<std::vector<float>> &inputs,
           const std::vector<float> &scalars, std::vector<float> &output);
  // Upload a snapshot of the same arguments as run, invalidating the result.
  // An argument error leaves the previously uploaded values unchanged.
  void upload(const std::vector<std::vector<float>> &inputs,
              const std::vector<float> &scalars);
  // Reuse the latest upload or run without any host transfers. Throws
  // std::logic_error if no inputs have been uploaded.
  void dispatch();
  // Copy the last result to the host. Throws std::logic_error if no dispatch
  // has completed since the last upload.
  void download(std::vector<float> &output);

  // Run the same map and return the device timestamp interval around dispatch.
  // Throws for an empty map or a compute queue without timestamp support.
  double timeDispatchNs(const std::vector<std::vector<float>> &inputs,
                        const std::vector<float> &scalars,
                        std::vector<float> &output);
  std::string deviceName() const;
  DeviceInfo deviceInfo() const;

private:
  struct State;
  std::unique_ptr<State> state;
};
} // namespace sisal::vulkan
