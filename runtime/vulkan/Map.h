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

// Select one Vulkan device and compute queue for multiple maps. Serialize
// construction, execution and destruction of maps sharing the same device.
class Device {
public:
  explicit Device(uint32_t index = 0);
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

private:
  friend class Map;
  struct State;
  std::shared_ptr<State> state;
};

// Reuse compute pipelines and buffers for a fixed map length. Calls
// are synchronous. Invalid arguments and Vulkan failures throw exceptions.
class Map {
public:
  Map(const Kernel &kernel, size_t length, uint32_t deviceIndex = 0);
  // In a nonempty chain the result of each kernel supplies the next kernel's
  // first array. Supply the other arrays and all scalars in kernel order.
  Map(const std::vector<Kernel> &kernels, size_t length,
      uint32_t deviceIndex = 0);
  // Maps retain the device independently and always own their own buffers.
  Map(const Device &device, const std::vector<Kernel> &kernels, size_t length);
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

  // Return the device timestamp interval around all dispatches and barriers
  // between them, excluding transfers to and from the host.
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
