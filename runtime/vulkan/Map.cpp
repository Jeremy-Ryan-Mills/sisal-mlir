#include "Map.h"
#include "GPUABI.h"
#include <array>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vulkan/vulkan.hpp>

namespace sisal::vulkan {
namespace {
static_assert(sizeof(float) == sizeof(uint32_t) &&
              std::numeric_limits<float>::is_iec559);

std::vector<uint32_t> readShader(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    throw std::runtime_error("cannot open shader: " + path);
  std::streamoff bytes = file.tellg();
  if (bytes < 20 || bytes % sizeof(uint32_t))
    throw std::runtime_error("invalid SPIR-V size: " + path);
  std::vector<uint32_t> words(bytes / sizeof(uint32_t));
  if (!file.seekg(0).read(reinterpret_cast<char *>(words.data()), bytes))
    throw std::runtime_error("cannot read shader: " + path);
  if (words.front() != 0x07230203)
    throw std::runtime_error("invalid SPIR-V magic number: " + path);
  return words;
}

uint32_t computeFamily(const std::vector<vk::QueueFamilyProperties> &families) {
  for (uint32_t i = 0; i < families.size(); ++i)
    if (families[i].queueFlags & vk::QueueFlagBits::eCompute)
      return i;
  throw std::runtime_error("selected Vulkan device has no compute queue");
}

vk::DeviceSize parameterBytes(uint32_t scalars) {
  return (uint64_t{scalars} + 1) * sizeof(uint32_t);
}

uint32_t groupCount(uint32_t count) {
  return count ? (count - 1) / mapWorkgroupSize + 1 : 0;
}
} // namespace

// Keep Vulkan-Hpp dispatch and ownership types inside one translation unit.
// Its dispatch loader has a different layout in debug and release builds.
struct Device::State {
  explicit State(uint32_t deviceIndex);
  vk::Device open();

  vk::UniqueInstance instance;
  vk::PhysicalDevice physical;
  vk::PhysicalDeviceProperties properties;
  uint32_t family, timestampValidBits;
  vk::UniqueDevice device;
  vk::Queue queue;
  size_t activeAllocations = 0;
};

Device::Device(uint32_t index) : state(std::make_shared<State>(index)) {}

Device::State::State(uint32_t deviceIndex) {
  vk::ApplicationInfo app("sisal-mlir", 1, nullptr, 0, VK_API_VERSION_1_1);
  instance = vk::createInstanceUnique({{}, &app});
  auto devices = instance->enumeratePhysicalDevices();
  if (deviceIndex >= devices.size())
    throw std::runtime_error("Vulkan device index " +
                             std::to_string(deviceIndex) + " is unavailable");
  physical = devices[deviceIndex];
  properties = physical.getProperties();
  if (properties.apiVersion < VK_API_VERSION_1_1)
    throw std::runtime_error("SISAL shaders require Vulkan 1.1");

  auto families = physical.getQueueFamilyProperties();
  family = computeFamily(families);
  timestampValidBits = families[family].timestampValidBits;
}

// Empty maps need device limits but never submit commands.
vk::Device Device::State::open() {
  if (device)
    return *device;
  float priority = 1.0F;
  vk::DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
  device = physical.createDeviceUnique({{}, queueInfo});
  queue = device->getQueue(family, 0);
  return *device;
}

struct Map::State {
  enum class Resident { None, Inputs, Result };

  State(const Device &owner, const std::vector<Kernel> &kernels, size_t length);
  ~State() { context->activeAllocations -= allocationCount; }
  void run(vk::CommandBuffer compute,
           const std::vector<std::vector<float>> &inputs,
           const std::vector<float> &scalars, std::vector<float> &output);
  void stageInputs(const std::vector<std::vector<float>> &inputs,
                   const std::vector<float> &scalars);
  void copyOutput(std::vector<float> &output);
  void submit(std::initializer_list<vk::CommandBuffer> commands,
              Resident completed);
  void createChain(const std::vector<Kernel> &kernels);

  struct Buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer handle;
  };

  struct Upload {
    Buffer staging, storage;
  };

  struct Step {
    uint32_t scalars;
    Upload parameters;
    vk::UniqueDescriptorSetLayout setLayout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet descriptors;
    vk::UniquePipelineLayout pipelineLayout;
    vk::UniquePipeline pipeline;
  };

  Buffer allocate(vk::DeviceSize bytes, vk::BufferUsageFlags usage,
                  vk::MemoryPropertyFlags properties,
                  vk::MemoryPropertyFlags preferred = {});
  Upload allocateUpload(vk::DeviceSize bytes);
  void createPipeline(Step &step, const Kernel &kernel,
                      const std::vector<vk::Buffer> &buffers);
  vk::CommandBuffer beginCommands();
  vk::CommandBuffer recordUpload();
  vk::CommandBuffer recordDispatch(vk::QueryPool timestamps = {});
  vk::CommandBuffer recordDownload();

  size_t inputCount = 1, scalarCount = 0;
  uint32_t count;
  Resident resident = Resident::None;
  std::shared_ptr<Device::State> context;
  size_t allocationCount = 0;
  vk::Device device;
  std::vector<Upload> vectors;
  Buffer readback;
  std::array<Buffer, 2> results;
  std::vector<Step> steps;
  vk::UniqueQueryPool queries;
  vk::UniqueCommandPool commandPool;
  vk::CommandBuffer upload, compute, download, timedCompute;
};

Map::Map(const Kernel &kernel, size_t length, uint32_t deviceIndex)
    : Map(std::vector<Kernel>{kernel}, length, deviceIndex) {}

Map::Map(const std::vector<Kernel> &kernels, size_t length,
         uint32_t deviceIndex)
    : Map(Device(deviceIndex), kernels, length) {}

Map::Map(const Device &device, const std::vector<Kernel> &kernels,
         size_t length)
    : state(std::make_unique<State>(device, kernels, length)) {}

Map::~Map() = default;

std::string Map::deviceName() const {
  return state->context->properties.deviceName.data();
}

DeviceInfo Map::deviceInfo() const {
  const auto &properties = state->context->properties;
  return {deviceName(),
          vk::to_string(properties.deviceType),
          properties.vendorID,
          properties.deviceID,
          properties.apiVersion,
          properties.driverVersion,
          state->context->timestampValidBits,
          properties.limits.timestampPeriod};
}

Map::State::State(const Device &owner, const std::vector<Kernel> &kernels,
                  size_t length)
    : context(owner.state) {
  if (kernels.empty())
    throw std::invalid_argument("expected at least one map kernel");
  for (const auto &kernel : kernels) {
    if (!kernel.inputs || kernel.entry.empty())
      throw std::invalid_argument(
          "expected a map entry point and at least one input");
    // Only the first kernel's first input comes from the host.
    inputCount += kernel.inputs - 1;
    scalarCount += kernel.scalars;
  }
  if (length > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument(
        "map length exceeds the 32-bit kernel interface");
  count = static_cast<uint32_t>(length);

  const auto &limits = context->properties.limits;
  if (groupCount(count) > limits.maxComputeWorkGroupCount[0] ||
      mapWorkgroupSize > limits.maxComputeWorkGroupSize[0] ||
      mapWorkgroupSize > limits.maxComputeWorkGroupInvocations)
    throw std::invalid_argument("map dispatch exceeds Vulkan workgroup limits");
  if (!count)
    return;

  device = context->open();
  createChain(kernels);
  commandPool = device.createCommandPoolUnique({{}, context->family});
  upload = recordUpload();
  compute = recordDispatch();
  download = recordDownload();
  // Publish the charge only after all allocations and recording succeeded.
  context->activeAllocations += allocationCount;
}

void Map::State::createChain(const std::vector<Kernel> &kernels) {
  const auto &limits = context->properties.limits;
  vk::DeviceSize vectorBytes = uint64_t{count} * sizeof(float);
  for (const auto &kernel : kernels) {
    uint64_t bindings = uint64_t{kernel.inputs} + 2;
    if (bindings > limits.maxPerStageDescriptorStorageBuffers ||
        bindings > limits.maxDescriptorSetStorageBuffers ||
        bindings > limits.maxPerStageResources)
      throw std::invalid_argument(
          "map exceeds Vulkan storage buffer binding limits");
    if (vectorBytes > limits.maxStorageBufferRange ||
        parameterBytes(kernel.scalars) > limits.maxStorageBufferRange)
      throw std::invalid_argument(
          "map exceeds Vulkan storage buffer size limit");
  }

  // Two buffers per upload, one for readback and at most two for results.
  size_t resultCount = kernels.size() == 1 ? 1 : 2;
  allocationCount = 2 * (inputCount + kernels.size()) + 1 + resultCount;
  if (allocationCount >
      limits.maxMemoryAllocationCount - context->activeAllocations)
    throw std::invalid_argument(
        "map chain exceeds Vulkan memory allocation limit");

  vectors.reserve(inputCount);
  for (size_t i = 0; i < inputCount; ++i)
    vectors.push_back(allocateUpload(vectorBytes));
  // Sequential CPU reads from uncached staging memory can dominate readback.
  using Memory = vk::MemoryPropertyFlagBits;
  using Usage = vk::BufferUsageFlagBits;
  readback = allocate(vectorBytes, Usage::eTransferDst,
                      Memory::eHostVisible | Memory::eHostCoherent,
                      Memory::eHostCached);
  for (size_t i = 0; i < resultCount; ++i)
    results[i] =
        allocate(vectorBytes, Usage::eStorageBuffer | Usage::eTransferSrc,
                 Memory::eDeviceLocal);

  steps.resize(kernels.size());
  size_t nextInput = 0;
  for (size_t i = 0; i < kernels.size(); ++i) {
    const auto &kernel = kernels[i];
    auto &step = steps[i];
    step.scalars = kernel.scalars;
    step.parameters = allocateUpload(parameterBytes(step.scalars));
    std::vector<vk::Buffer> bindings;
    if (i)
      bindings.push_back(*results[(i - 1) % 2].handle);
    while (bindings.size() < kernel.inputs)
      bindings.push_back(*vectors[nextInput++].storage.handle);
    bindings.push_back(*results[i % 2].handle);
    bindings.push_back(*step.parameters.storage.handle);
    createPipeline(step, kernel, bindings);
  }
}

Map::State::Upload Map::State::allocateUpload(vk::DeviceSize bytes) {
  using Memory = vk::MemoryPropertyFlagBits;
  using Usage = vk::BufferUsageFlagBits;
  return {allocate(bytes, Usage::eTransferSrc,
                   Memory::eHostVisible | Memory::eHostCoherent),
          allocate(bytes, Usage::eStorageBuffer | Usage::eTransferDst,
                   Memory::eDeviceLocal)};
}

Map::State::Buffer Map::State::allocate(vk::DeviceSize bytes,
                                        vk::BufferUsageFlags usage,
                                        vk::MemoryPropertyFlags properties,
                                        vk::MemoryPropertyFlags preferred) {
  Buffer buffer;
  buffer.handle = device.createBufferUnique({{}, bytes, usage});
  auto required = device.getBufferMemoryRequirements(*buffer.handle);
  auto memory = context->physical.getMemoryProperties();
  std::optional<uint32_t> selected;
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    auto flags = memory.memoryTypes[i].propertyFlags;
    if (!(required.memoryTypeBits & (1u << i)) ||
        (flags & properties) != properties)
      continue;
    if ((flags & preferred) == preferred) {
      selected = i;
      break;
    }
    if (!selected)
      selected = i;
  }
  if (!selected)
    throw std::runtime_error("no compatible Vulkan memory type for map buffer");
  buffer.memory = device.allocateMemoryUnique({required.size, *selected});
  device.bindBufferMemory(*buffer.handle, *buffer.memory, 0);
  return buffer;
}

void Map::State::createPipeline(Step &step, const Kernel &kernel,
                                const std::vector<vk::Buffer> &buffers) {
  auto type = vk::DescriptorType::eStorageBuffer;
  auto compute = vk::ShaderStageFlagBits::eCompute;
  std::vector<vk::DescriptorSetLayoutBinding> bindings;
  for (uint32_t i = 0; i < buffers.size(); ++i)
    bindings.emplace_back(i, type, 1, compute);
  step.setLayout = device.createDescriptorSetLayoutUnique({{}, bindings});
  vk::DescriptorPoolSize size(type, static_cast<uint32_t>(buffers.size()));
  step.pool = device.createDescriptorPoolUnique({{}, 1, size});
  step.descriptors =
      device.allocateDescriptorSets({*step.pool, *step.setLayout}).front();
  for (uint32_t i = 0; i < buffers.size(); ++i) {
    vk::DescriptorBufferInfo info(buffers[i], 0, VK_WHOLE_SIZE);
    vk::WriteDescriptorSet write(step.descriptors, i, 0, 1, type, nullptr,
                                 &info);
    device.updateDescriptorSets(write, {});
  }

  auto code = readShader(kernel.path);
  auto shader = device.createShaderModuleUnique({{}, code});
  step.pipelineLayout =
      device.createPipelineLayoutUnique({{}, *step.setLayout});
  vk::PipelineShaderStageCreateInfo stage({}, compute, *shader,
                                          kernel.entry.c_str());
  auto created =
      device.createComputePipelineUnique({}, {{}, stage, *step.pipelineLayout});
  if (created.result != vk::Result::eSuccess)
    throw std::runtime_error("Vulkan compute pipeline creation failed");
  step.pipeline = std::move(created.value);
}

vk::CommandBuffer Map::State::beginCommands() {
  auto commands = device
                      .allocateCommandBuffers(
                          {*commandPool, vk::CommandBufferLevel::ePrimary, 1})
                      .front();
  commands.begin(vk::CommandBufferBeginInfo{});
  return commands;
}

vk::CommandBuffer Map::State::recordUpload() {
  auto commands = beginCommands();
  vk::BufferCopy vectorCopy(0, 0, count * sizeof(float));
  for (const auto &vector : vectors)
    commands.copyBuffer(*vector.staging.handle, *vector.storage.handle,
                        vectorCopy);
  for (const auto &step : steps) {
    const auto &params = step.parameters;
    commands.copyBuffer(*params.staging.handle, *params.storage.handle,
                        vk::BufferCopy(0, 0, parameterBytes(step.scalars)));
  }
  commands.end();
  return commands;
}

vk::CommandBuffer Map::State::recordDispatch(vk::QueryPool timestamps) {
  using Access = vk::AccessFlagBits;
  using Stage = vk::PipelineStageFlagBits;
  auto commands = beginCommands();
  if (timestamps)
    commands.resetQueryPool(timestamps, 0, 2);
  // In the timed buffer, keep both transfers outside the timestamp interval.
  vk::PipelineStageFlags start = Stage::eComputeShader;
  vk::PipelineStageFlags end = Stage::eComputeShader;
  if (timestamps) {
    start |= Stage::eTopOfPipe;
    end |= Stage::eBottomOfPipe;
  }
  // A repeated resident dispatch also overwrites the previous result.
  commands.pipelineBarrier(
      Stage::eTransfer | Stage::eComputeShader, start, {},
      vk::MemoryBarrier(Access::eTransferWrite | Access::eShaderWrite,
                        Access::eShaderRead | Access::eShaderWrite),
      {}, {});
  if (timestamps)
    commands.writeTimestamp(Stage::eTopOfPipe, timestamps, 0);
  for (size_t i = 0; i < steps.size(); ++i) {
    // Each step consumes the previous output. From step three onward it also
    // reuses the buffer the preceding step just finished reading.
    if (i)
      commands.pipelineBarrier(
          Stage::eComputeShader, Stage::eComputeShader, {},
          vk::MemoryBarrier(Access::eShaderWrite,
                            Access::eShaderRead | Access::eShaderWrite),
          {}, {});
    const auto &step = steps[i];
    commands.bindPipeline(vk::PipelineBindPoint::eCompute, *step.pipeline);
    commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                *step.pipelineLayout, 0, step.descriptors, {});
    commands.dispatch(groupCount(count), 1, 1);
  }
  if (timestamps)
    commands.writeTimestamp(Stage::eBottomOfPipe, timestamps, 1);
  commands.pipelineBarrier(
      end, Stage::eTransfer, {},
      vk::MemoryBarrier(Access::eShaderWrite, Access::eTransferRead), {}, {});
  commands.end();
  return commands;
}

vk::CommandBuffer Map::State::recordDownload() {
  using Access = vk::AccessFlagBits;
  using Stage = vk::PipelineStageFlagBits;
  auto commands = beginCommands();
  vk::BufferCopy vectorCopy(0, 0, count * sizeof(float));
  commands.copyBuffer(*results[(steps.size() - 1) % 2].handle, *readback.handle,
                      vectorCopy);
  commands.pipelineBarrier(
      Stage::eTransfer, Stage::eHost, {},
      vk::MemoryBarrier(Access::eTransferWrite, Access::eHostRead), {}, {});
  commands.end();
  return commands;
}

void Map::run(const std::vector<std::vector<float>> &inputs,
              const std::vector<float> &scalars, std::vector<float> &output) {
  state->run(state->compute, inputs, scalars, output);
}

void Map::upload(const std::vector<std::vector<float>> &inputs,
                 const std::vector<float> &scalars) {
  state->stageInputs(inputs, scalars);
  state->submit({state->upload}, State::Resident::Inputs);
}

void Map::dispatch() {
  if (state->resident == State::Resident::None)
    throw std::logic_error("upload map inputs before dispatch");
  state->submit({state->compute}, State::Resident::Result);
}

void Map::download(std::vector<float> &output) {
  if (state->resident != State::Resident::Result)
    throw std::logic_error("dispatch the map before downloading its result");
  state->submit({state->download}, State::Resident::Result);
  state->copyOutput(output);
}

double Map::timeDispatchNs(const std::vector<std::vector<float>> &inputs,
                           const std::vector<float> &scalars,
                           std::vector<float> &output) {
  if (!state->count)
    throw std::invalid_argument("cannot time an empty Vulkan dispatch");
  auto bits = state->context->timestampValidBits;
  double period = state->context->properties.limits.timestampPeriod;
  if (!bits || period <= 0)
    throw std::runtime_error(
        "Vulkan compute queue does not support timestamps");
  if (!state->timedCompute) {
    state->queries =
        state->device.createQueryPoolUnique({{}, vk::QueryType::eTimestamp, 2});
    state->timedCompute = state->recordDispatch(*state->queries);
  }
  state->run(state->timedCompute, inputs, scalars, output);
  uint64_t ticks[2];
  auto result = state->device.getQueryPoolResults(
      *state->queries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t),
      vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
  if (result != vk::Result::eSuccess)
    throw std::runtime_error("cannot read Vulkan timestamps: " +
                             vk::to_string(result));
  // Subtract modulo the queue's counter width, including a possible wrap.
  uint64_t mask = std::numeric_limits<uint64_t>::max() >> (64 - bits);
  return ((ticks[1] - ticks[0]) & mask) * period;
}

void Map::State::submit(std::initializer_list<vk::CommandBuffer> commands,
                        Resident completed) {
  resident = Resident::None;
  if (count) {
    context->queue.submit(vk::SubmitInfo({}, {}, commands));
    context->queue.waitIdle();
  }
  resident = completed;
}

void Map::State::run(vk::CommandBuffer compute,
                     const std::vector<std::vector<float>> &inputs,
                     const std::vector<float> &scalars,
                     std::vector<float> &output) {
  stageInputs(inputs, scalars);
  submit({upload, compute, download}, Resident::Result);
  copyOutput(output);
}

void Map::State::stageInputs(const std::vector<std::vector<float>> &inputs,
                             const std::vector<float> &scalars) {
  if (inputs.size() != inputCount || scalars.size() != scalarCount)
    throw std::invalid_argument("argument count does not match map signature");
  for (const auto &input : inputs)
    if (input.size() != count)
      throw std::invalid_argument(
          "input slice length does not match map length");
  if (!count)
    return;
  size_t bytes = count * sizeof(float);
  for (size_t i = 0; i < inputCount; ++i) {
    auto memory = *vectors[i].staging.memory;
    std::memcpy(device.mapMemory(memory, 0, bytes), inputs[i].data(), bytes);
    device.unmapMemory(memory);
  }
  size_t offset = 0;
  for (const auto &step : steps) {
    auto params = *step.parameters.staging.memory;
    auto *words = static_cast<uint32_t *>(
        device.mapMemory(params, 0, parameterBytes(step.scalars)));
    words[0] = count;
    if (step.scalars)
      std::memcpy(words + 1, scalars.data() + offset,
                  step.scalars * sizeof(float));
    offset += step.scalars;
    device.unmapMemory(params);
  }
}

void Map::State::copyOutput(std::vector<float> &output) {
  output.resize(count);
  if (!count)
    return;
  size_t bytes = count * sizeof(float);
  auto memory = *readback.memory;
  std::memcpy(output.data(), device.mapMemory(memory, 0, bytes), bytes);
  device.unmapMemory(memory);
}
} // namespace sisal::vulkan
