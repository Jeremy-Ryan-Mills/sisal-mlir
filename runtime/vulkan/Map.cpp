#include "Map.h"
#include "GPUABI.h"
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

uint32_t groupCount(uint32_t count) {
  return count ? (count - 1) / mapWorkgroupSize + 1 : 0;
}
} // namespace

// Keep Vulkan-Hpp dispatch and ownership types inside one translation unit.
// Its dispatch loader has a different layout in debug and release builds.
struct Map::State {
  enum class Resident { None, Inputs, Result };

  State(const Kernel &kernel, size_t length, uint32_t deviceIndex);
  void run(vk::CommandBuffer compute,
           const std::vector<std::vector<float>> &inputs,
           const std::vector<float> &scalars, std::vector<float> &output);
  void stageInputs(const std::vector<std::vector<float>> &inputs,
                   const std::vector<float> &scalars);
  void copyOutput(std::vector<float> &output);
  void submit(std::initializer_list<vk::CommandBuffer> commands,
              Resident completed);
  void createBuffers();

  struct Buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer handle;
  };

  Buffer allocate(vk::DeviceSize bytes, vk::BufferUsageFlags usage,
                  vk::MemoryPropertyFlags properties,
                  vk::MemoryPropertyFlags preferred = {});
  void createPipeline(const Kernel &kernel);
  vk::CommandBuffer beginCommands();
  vk::CommandBuffer recordUpload();
  vk::CommandBuffer recordDispatch(vk::QueryPool timestamps = {});
  vk::CommandBuffer recordDownload();

  uint32_t inputCount, scalarCount, count;
  Resident resident = Resident::None;
  vk::UniqueInstance instance;
  vk::PhysicalDevice physical;
  vk::PhysicalDeviceProperties deviceProperties;
  uint32_t timestampValidBits;
  vk::UniqueDevice device;
  vk::Queue queue;
  std::vector<Buffer> staging, storage;
  vk::UniqueDescriptorSetLayout setLayout;
  vk::UniqueDescriptorPool pool;
  vk::DescriptorSet descriptors;
  vk::UniquePipelineLayout pipelineLayout;
  vk::UniquePipeline pipeline;
  vk::UniqueQueryPool queries;
  vk::UniqueCommandPool commandPool;
  vk::CommandBuffer upload, compute, download, timedCompute;
};

Map::Map(const Kernel &kernel, size_t length, uint32_t deviceIndex)
    : state(std::make_unique<State>(kernel, length, deviceIndex)) {}

Map::~Map() = default;

std::string Map::deviceName() const {
  return state->deviceProperties.deviceName.data();
}

DeviceInfo Map::deviceInfo() const {
  const auto &properties = state->deviceProperties;
  return {deviceName(),
          vk::to_string(properties.deviceType),
          properties.vendorID,
          properties.deviceID,
          properties.apiVersion,
          properties.driverVersion,
          state->timestampValidBits,
          properties.limits.timestampPeriod};
}

Map::State::State(const Kernel &kernel, size_t length, uint32_t deviceIndex)
    : inputCount(kernel.inputs), scalarCount(kernel.scalars), count(0) {
  if (!inputCount || kernel.entry.empty())
    throw std::invalid_argument(
        "expected a map entry point and at least one input");
  if (length > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument(
        "map length exceeds the 32-bit kernel interface");
  count = static_cast<uint32_t>(length);

  vk::ApplicationInfo app("sisal-mlir", 1, nullptr, 0, VK_API_VERSION_1_1);
  instance = vk::createInstanceUnique({{}, &app});
  auto devices = instance->enumeratePhysicalDevices();
  if (deviceIndex >= devices.size())
    throw std::runtime_error("Vulkan device index " +
                             std::to_string(deviceIndex) + " is unavailable");
  physical = devices[deviceIndex];
  deviceProperties = physical.getProperties();
  if (deviceProperties.apiVersion < VK_API_VERSION_1_1)
    throw std::runtime_error("SISAL shaders require Vulkan 1.1");

  const auto &limits = deviceProperties.limits;
  if (groupCount(count) > limits.maxComputeWorkGroupCount[0] ||
      mapWorkgroupSize > limits.maxComputeWorkGroupSize[0] ||
      mapWorkgroupSize > limits.maxComputeWorkGroupInvocations)
    throw std::invalid_argument("map dispatch exceeds Vulkan workgroup limits");
  auto families = physical.getQueueFamilyProperties();
  uint32_t family = computeFamily(families);
  timestampValidBits = families[family].timestampValidBits;
  if (!count)
    return;

  float priority = 1.0F;
  vk::DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
  device = physical.createDeviceUnique({{}, queueInfo});
  queue = device->getQueue(family, 0);
  createBuffers();
  createPipeline(kernel);
  commandPool = device->createCommandPoolUnique({{}, family});
  upload = recordUpload();
  compute = recordDispatch();
  download = recordDownload();
}

void Map::State::createBuffers() {
  const auto &limits = deviceProperties.limits;
  uint64_t bindings = uint64_t{inputCount} + 2;
  if (bindings > limits.maxPerStageDescriptorStorageBuffers ||
      bindings > limits.maxDescriptorSetStorageBuffers ||
      bindings > limits.maxPerStageResources)
    throw std::invalid_argument(
        "map exceeds Vulkan storage buffer binding limits");
  vk::DeviceSize vectorBytes = uint64_t{count} * sizeof(float);
  vk::DeviceSize paramBytes = (uint64_t{scalarCount} + 1) * sizeof(uint32_t);
  if (vectorBytes > limits.maxStorageBufferRange ||
      paramBytes > limits.maxStorageBufferRange)
    throw std::invalid_argument("map exceeds Vulkan storage buffer size limit");
  for (uint32_t i = 0; i < bindings; ++i) {
    auto bytes = i == inputCount + 1 ? paramBytes : vectorBytes;
    auto src = vk::BufferUsageFlagBits::eTransferSrc;
    auto dst = vk::BufferUsageFlagBits::eTransferDst;
    bool output = i == inputCount;
    auto host = vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent;
    // Sequential CPU reads from uncached staging memory can dominate readback.
    vk::MemoryPropertyFlags preferred;
    if (output)
      preferred = vk::MemoryPropertyFlagBits::eHostCached;
    staging.push_back(allocate(bytes, output ? dst : src, host, preferred));
    storage.push_back(allocate(
        bytes, vk::BufferUsageFlagBits::eStorageBuffer | (output ? src : dst),
        vk::MemoryPropertyFlagBits::eDeviceLocal));
  }
}

Map::State::Buffer Map::State::allocate(vk::DeviceSize bytes,
                                        vk::BufferUsageFlags usage,
                                        vk::MemoryPropertyFlags properties,
                                        vk::MemoryPropertyFlags preferred) {
  Buffer buffer;
  buffer.handle = device->createBufferUnique({{}, bytes, usage});
  auto required = device->getBufferMemoryRequirements(*buffer.handle);
  auto memory = physical.getMemoryProperties();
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
  buffer.memory = device->allocateMemoryUnique({required.size, *selected});
  device->bindBufferMemory(*buffer.handle, *buffer.memory, 0);
  return buffer;
}

void Map::State::createPipeline(const Kernel &kernel) {
  auto type = vk::DescriptorType::eStorageBuffer;
  auto compute = vk::ShaderStageFlagBits::eCompute;
  std::vector<vk::DescriptorSetLayoutBinding> bindings;
  for (uint32_t i = 0; i < storage.size(); ++i)
    bindings.emplace_back(i, type, 1, compute);
  setLayout = device->createDescriptorSetLayoutUnique({{}, bindings});
  vk::DescriptorPoolSize size(type, static_cast<uint32_t>(storage.size()));
  pool = device->createDescriptorPoolUnique({{}, 1, size});
  descriptors = device->allocateDescriptorSets({*pool, *setLayout}).front();
  for (uint32_t i = 0; i < storage.size(); ++i) {
    vk::DescriptorBufferInfo info(*storage[i].handle, 0, VK_WHOLE_SIZE);
    vk::WriteDescriptorSet write(descriptors, i, 0, 1, type, nullptr, &info);
    device->updateDescriptorSets(write, {});
  }

  auto code = readShader(kernel.path);
  auto shader = device->createShaderModuleUnique({{}, code});
  pipelineLayout = device->createPipelineLayoutUnique({{}, *setLayout});
  vk::PipelineShaderStageCreateInfo stage({}, compute, *shader,
                                          kernel.entry.c_str());
  auto created =
      device->createComputePipelineUnique({}, {{}, stage, *pipelineLayout});
  if (created.result != vk::Result::eSuccess)
    throw std::runtime_error("Vulkan compute pipeline creation failed");
  pipeline = std::move(created.value);
}

vk::CommandBuffer Map::State::beginCommands() {
  auto commands = device
                      ->allocateCommandBuffers(
                          {*commandPool, vk::CommandBufferLevel::ePrimary, 1})
                      .front();
  commands.begin(vk::CommandBufferBeginInfo{});
  return commands;
}

vk::CommandBuffer Map::State::recordUpload() {
  auto commands = beginCommands();
  vk::BufferCopy vectorCopy(0, 0, count * sizeof(float));
  for (uint32_t i = 0; i < inputCount; ++i)
    commands.copyBuffer(*staging[i].handle, *storage[i].handle, vectorCopy);
  vk::BufferCopy paramsCopy(0, 0, (scalarCount + 1) * sizeof(uint32_t));
  commands.copyBuffer(*staging.back().handle, *storage.back().handle,
                      paramsCopy);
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
  commands.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout,
                              0, descriptors, {});
  if (timestamps)
    commands.writeTimestamp(Stage::eTopOfPipe, timestamps, 0);
  commands.dispatch(groupCount(count), 1, 1);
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
  commands.copyBuffer(*storage[inputCount].handle, *staging[inputCount].handle,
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
  auto bits = state->timestampValidBits;
  double period = state->deviceProperties.limits.timestampPeriod;
  if (!bits || period <= 0)
    throw std::runtime_error(
        "Vulkan compute queue does not support timestamps");
  if (!state->timedCompute) {
    state->queries = state->device->createQueryPoolUnique(
        {{}, vk::QueryType::eTimestamp, 2});
    state->timedCompute = state->recordDispatch(*state->queries);
  }
  state->run(state->timedCompute, inputs, scalars, output);
  uint64_t ticks[2];
  auto result = state->device->getQueryPoolResults(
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
    queue.submit(vk::SubmitInfo({}, {}, commands));
    queue.waitIdle();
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
  for (uint32_t i = 0; i < inputCount; ++i) {
    auto memory = *staging[i].memory;
    std::memcpy(device->mapMemory(memory, 0, bytes), inputs[i].data(), bytes);
    device->unmapMemory(memory);
  }
  auto params = *staging.back().memory;
  auto *words = static_cast<uint32_t *>(
      device->mapMemory(params, 0, (scalarCount + 1) * sizeof(uint32_t)));
  words[0] = count;
  if (scalarCount)
    std::memcpy(words + 1, scalars.data(), scalarCount * sizeof(float));
  device->unmapMemory(params);
}

void Map::State::copyOutput(std::vector<float> &output) {
  output.resize(count);
  if (!count)
    return;
  size_t bytes = count * sizeof(float);
  auto memory = *staging[inputCount].memory;
  std::memcpy(output.data(), device->mapMemory(memory, 0, bytes), bytes);
  device->unmapMemory(memory);
}
} // namespace sisal::vulkan
