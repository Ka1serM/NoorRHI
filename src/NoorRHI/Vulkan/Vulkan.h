#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <vulkan/vulkan.hpp>

#include "NoorRHI/Core/Backend.h"
#include "NoorRHI/Core/RangeAllocator.h"

namespace NoorRHI::Backend {

inline constexpr std::size_t argumentAlignment = 16;
inline constexpr std::size_t argumentChunkBytes = 256u * 1024u;
inline constexpr std::size_t maxFreeChunks = 64;
inline constexpr std::size_t maxUploadBytes = std::size_t{128} << 20;
inline constexpr std::uint32_t samplerBinding = 0;
inline constexpr std::uint32_t sampledImageBinding = 2;
inline constexpr std::uint32_t storageImageBinding = 3;
inline constexpr std::uint32_t bindlessSet = maxBindGroups;

#if defined(_WIN32)
//! Windows shares memory and semaphores as NT handles, other systems as file descriptors.
inline constexpr vk::ExternalMemoryHandleTypeFlagBits externalMemoryHandle = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
inline constexpr vk::ExternalSemaphoreHandleTypeFlagBits externalSemaphoreHandle = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32;
inline constexpr const char* externalMemoryExtension = "VK_KHR_external_memory_win32";
inline constexpr const char* externalSemaphoreExtension = "VK_KHR_external_semaphore_win32";
#else
inline constexpr vk::ExternalMemoryHandleTypeFlagBits externalMemoryHandle = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd;
inline constexpr vk::ExternalSemaphoreHandleTypeFlagBits externalSemaphoreHandle = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueFd;
inline constexpr const char* externalMemoryExtension = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
inline constexpr const char* externalSemaphoreExtension = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif

vk::Format getVulkanFormat(ImageFormat format);
constexpr bool hasDepthComponent(const vk::Format format) {
    return format != vk::Format::eS8Uint;
}
std::unexpected<Error> failVulkan(vk::Result result, std::string_view operation);
std::expected<void, Error> checkVulkan(vk::Result result, std::string_view operation);

template <class T>
std::expected<T, Error> checkVulkan(vk::ResultValue<T>&& result, const std::string_view operation) {
    if (result.result != vk::Result::eSuccess)
        return failVulkan(result.result, operation);
    return std::move(result.value);
}

struct VulkanDevice;
std::expected<vk::UniqueShaderModule, Error> createShaderModule(const VulkanDevice& device, const Shader& shader);

//! The bool specialization constants that a shader sets to true; a constant id that the module does not have leaves the pipeline as it is.
struct Specialization {
    explicit Specialization(const Shader& shader);
    Specialization(const Specialization&) = delete;
    Specialization& operator=(const Specialization&) = delete;

    //! The info for the stage, or null when the shader sets no constant.
    const vk::SpecializationInfo* get() const { return info.mapEntryCount != 0 ? &info : nullptr; }

    std::array<vk::SpecializationMapEntry, 32> entries;
    std::array<vk::Bool32, 32> values{};
    vk::SpecializationInfo info;
};

enum class MemoryKind : std::uint8_t { Device, Upload, Readback, Image };

struct Allocation {
    vk::Buffer buffer;
    vk::DeviceMemory memory;
    vk::DeviceSize offset = 0;
    vk::DeviceAddress address = 0;
    std::size_t size = 0;
    std::byte* mapped = nullptr;
    std::uint32_t heap = 0;
    std::uint32_t block = 0;
};

struct MemoryBlock {
    vk::DeviceMemory memory;
    vk::Buffer buffer;
    vk::DeviceAddress address = 0;
    std::byte* mapped = nullptr;
    RangeAllocator ranges;
};

struct MemoryHeap {
    MemoryKind kind = MemoryKind::Device;
    std::uint32_t typeIndex = 0;
    std::vector<MemoryBlock> blocks;
};

struct CommandPool {
    vk::UniqueCommandPool pool;
    vk::CommandBuffer commands;
};

struct ArgumentChunk {
    Allocation memory;
    std::size_t used = 0;
};

struct InFlight {
    std::uint64_t value = 0;
    CommandPool pool;
    std::vector<ArgumentChunk> chunks;
};

struct QueueState {
    std::uint32_t family = 0;
    vk::Queue queue;
    vk::UniqueSemaphore timeline;
    std::uint64_t submitted = 0;
    std::uint32_t timestampValidBits = 0;
    std::vector<CommandPool> freePools;
    std::deque<InFlight> inFlight;
};

struct Retired {
    std::uint64_t listWatermark = 0;
    std::array<std::uint64_t, queueCount> timelines{};
    bool snapshotted = false;
    std::function<void()> release;
};

struct SlotAllocator {
    std::uint32_t capacity = 0;
    std::uint32_t next = 1;
    std::vector<std::uint32_t> free;
};

struct Placement {
    vk::Buffer buffer;
    vk::DeviceSize offset = 0;
    vk::DeviceAddress address = 0;
};

struct BufferRange {
    vk::Buffer buffer;
    vk::DeviceSize offset = 0;
    vk::DeviceSize size = 0;
};

struct BinarySemaphores {
    vk::Semaphore wait;
    vk::Semaphore signal;
};

struct CompileState {
    std::expected<void, Error> wait();
    void finish(Compilation& pipeline, std::expected<void, Error> result);

    std::mutex mutex;
    std::condition_variable done;
    bool finished = false;
    std::optional<Error> error;
};

//! What a pipeline file is valid for: the pipeline cache UUID of the driver and the device.
struct PipelineIdentity {
    std::array<std::uint8_t, VK_UUID_SIZE> driver{};
    std::uint32_t vendorId = 0;
    std::uint32_t deviceId = 0;
};

PipelineIdentity getPipelineIdentity(const vk::PhysicalDeviceProperties& properties);

//! The pipeline cache of ray tracing pipelines and of the libraries that use the device, in one file of NoorRHI's own layout.
class PipelineCache {
public:
    std::expected<void, Error> open(vk::Device device, const std::filesystem::path& directory, const PipelineIdentity& identity);
    std::expected<void, Error> save();
    vk::PipelineCache getHandle() const { return *cache; }

private:
    vk::Device device;
    PipelineIdentity identity;
    std::filesystem::path path;
    std::mutex saveMutex;
    vk::UniquePipelineCache cache;
};

//! Compute and graphics pipelines on disk, a checked file each, by driver: kept ones stay while used, passing ones share a bounded space.
class PipelineStore {
public:
    //! Makes a pipeline with the cache and the creation feedback, a vk::PipelineCreationFeedbackCreateInfo to chain, or null.
    using Create = std::function<std::expected<vk::Pipeline, Error>(vk::PipelineCache, const vk::PipelineCreationFeedbackCreateInfo*)>;

    std::expected<void, Error> open(vk::Device device, const std::filesystem::path& directory, const PipelineIdentity& identity);
    //! Makes the pipeline of key from its file where the driver finds it there, else compiles it and writes the file.
    std::expected<vk::Pipeline, Error> create(std::uint64_t key, bool keep, const Create& create) const;
    //! Drops the pipelines unused for long, the oldest passing ones past the bound, and files that writers left unfinished.
    void evict() const;

private:
    vk::Device device;
    PipelineIdentity identity;
    std::filesystem::path root;
    std::filesystem::path kept;
    std::filesystem::path passing;
};

struct VulkanCommandList;

//! A resource of zero means device addresses; otherwise it is an image handle and the range is unused.
struct CopyRange {
    std::uint64_t resource = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

struct VulkanDevice final : Device, std::enable_shared_from_this<VulkanDevice> {
    ~VulkanDevice() override;

    std::expected<Token, Error> submit(CommandList& list, std::span<const Token> waits) override;
    std::expected<void, Error> wait(Token token) override;
    bool isFinished(Token token) override;
    std::expected<void, Error> waitIdle() override;

    std::expected<void, Error> open(const DeviceConfig& config);
    std::expected<Allocation, Error> allocate(std::size_t size, MemoryKind kind, std::size_t alignment = argumentAlignment);
    std::expected<Allocation, Error> allocate(const vk::MemoryRequirements& requirements);
    void release(const Allocation& allocation);
    void retire(std::function<void()> release);
    std::unique_ptr<VulkanCommandList> openList(Queue queue);
    std::expected<Token, Error> submit(VulkanCommandList& list, std::span<const Token> waits, BinarySemaphores binary);
    std::expected<Token, Error> execute(const std::function<void(VulkanCommandList&)>& record);
    std::expected<void, Error> download(std::span<std::byte> destination, const std::function<void(vk::CommandBuffer, const Allocation&)>& record);
    std::expected<void, Error> limitUploads(Token token, std::size_t bytes);
    std::expected<std::shared_ptr<const BindLayout>, Error> getBindLayout(std::span<const BindingKind> kinds);
    //! The layout with the bind groups of layouts in sets 0 and 1, and the bindless heap in set 2.
    std::expected<vk::PipelineLayout, Error> getPipelineLayout(const BindLayouts& layouts);
    std::expected<BindLayouts, Error> getBindLayouts(const std::array<std::span<const BindingKind>, maxBindGroups>& kinds);
    void discard(VulkanCommandList& list);
    std::expected<std::uint32_t, Error> writeDescriptor(SlotAllocator& slots, std::uint32_t binding, vk::DescriptorType type,
                                                        const vk::DescriptorImageInfo& image);
    void releaseSlot(SlotAllocator& slots, std::uint32_t slot);
    std::optional<BufferRange> findBuffer(vk::DeviceAddress address);
    //! The fault that lost the device, as VK_EXT_device_fault reports it, or empty.
    std::string describeFault();
    vk::PipelineCache getPipelineCache(bool use) const { return use && pipelineCache ? pipelineCache->getHandle() : vk::PipelineCache{}; }
    QueueState& getQueue(const Queue queue) { return queues[static_cast<std::size_t>(queue)]; }
    void compile(std::function<void()> job);
    vk::Format getFormat(const ImageFormat format) const { return format == ImageFormat::S8Uint ? stencilFormat : getVulkanFormat(format); }
    vk::SharingMode getSharing() const { return sharedFamilies.size() > 1 ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive; }

    vk::detail::DynamicLoader loader;
    vk::UniqueInstance instance;
    vk::UniqueDebugUtilsMessengerEXT messenger;
    vk::PhysicalDevice physicalDevice;
    //! The smallest stencil format that the device renders to: S8 where it can, else one with depth that S8Uint images take.
    vk::Format stencilFormat = vk::Format::eUndefined;
    vk::UniqueDevice device;
    std::array<QueueState, queueCount> queues;
    std::vector<std::uint32_t> sharedFamilies;
    bool presentation = false;
    bool debugLabels = false;
    bool exportsMemory = false;
    bool exportsSemaphores = false;
    bool fifoLatestReady = false;
    bool reportsFaults = false;
    //! Whether compute pipelines print the statistics of their executables, as their register count, when NOORRHI_PIPELINE_STATISTICS is set.
    bool reportsStatistics = false;
    bool allowHardwareRayTracing = true;
    bool allowCooperativeMatrices = true;
    bool subgroupExtendedTypes = false;
    //! The alignment of host memory that a buffer imports with VK_EXT_external_memory_host; 0 without it.
    vk::DeviceSize hostImportAlignment = 0;
    vk::PhysicalDeviceAccelerationStructurePropertiesKHR accelerationProperties;
    vk::PhysicalDeviceRayTracingPipelinePropertiesKHR rayTracingProperties;
    float timestampPeriod = 1.0f;
    vk::UniqueDescriptorSetLayout emptyLayout;
    vk::UniqueDescriptorSetLayout descriptorLayout;
    vk::UniqueDescriptorPool descriptorPool;
    vk::DescriptorSet descriptorSet;
    vk::UniquePipelineLayout pipelineLayout;
    std::mutex descriptorMutex;
    std::mutex layoutMutex;
    std::map<std::vector<BindingKind>, std::shared_ptr<const BindLayout>> bindLayouts;
    std::map<std::array<const BindLayout*, maxBindGroups>, vk::UniquePipelineLayout> pipelineLayouts;
    SlotAllocator textureSlots;
    SlotAllocator samplerSlots;
    std::optional<PipelineCache> pipelineCache;
    std::optional<PipelineStore> pipelineStore;
    std::mutex rayTracingCompileMutex;

    std::mutex mutex;
    std::vector<Allocation> freeChunks;
    std::size_t uploadedBytes = 0;
    std::uint64_t nextListId = 1;
    std::set<std::uint64_t> openLists;
    std::deque<Retired> retired;

    std::mutex memoryMutex;
    std::vector<MemoryHeap> heaps;
    vk::PhysicalDeviceMemoryProperties memoryProperties;

    std::mutex compileMutex;
    std::condition_variable compileSignal;
    std::deque<std::function<void()>> compileJobs;
    std::vector<std::thread> compileThreads;
    bool stopCompiling = false;
    std::atomic<bool> savePending = false;

private:
    std::expected<void, Error> createInstance(const DeviceConfig& config);
    std::expected<vk::UniqueSurfaceKHR, Error> createProbeSurface(const DeviceConfig& config);
    std::expected<void, Error> selectPhysicalDevice(vk::SurfaceKHR probeSurface);
    std::expected<void, Error> createDevice(const DeviceConfig& config, vk::SurfaceKHR probeSurface);
    std::expected<void, Error> createMemoryHeaps();
    std::expected<std::uint32_t, Error> addBlock(std::uint32_t heapIndex, vk::DeviceSize size);
    std::expected<Allocation, Error> allocate(std::uint32_t heapIndex, vk::DeviceSize size, vk::DeviceSize alignment);
    vk::BufferUsageFlags getBlockUsage() const;
    void releaseMemoryHeaps();
    std::expected<void, Error> createQueues();
    std::expected<void, Error> createBindlessSet();
    void reap();
    void recycle(QueueState& queue, InFlight&& done);
};

struct VulkanBuffer final : Buffer {
    ~VulkanBuffer() override;

    std::expected<void, Error> clear() override;
    std::expected<void, Error> upload(std::span<const std::byte> data, std::size_t offset) override;
    std::expected<void, Error> download(std::span<std::byte> destination, std::size_t offset) override;

    std::shared_ptr<VulkanDevice> device;
    Allocation memory;
    std::size_t size = 0;
};

struct VulkanImage final : Image {
    ~VulkanImage() override;

    std::expected<void, Error> upload(std::span<const std::byte> levels, std::uint32_t levelCount) override;
    std::expected<void, Error> download(std::uint32_t x, std::uint32_t y, std::uint32_t regionWidth, std::uint32_t regionHeight, std::uint32_t level,
                                        std::span<std::byte> destination) override;

    std::shared_ptr<VulkanDevice> device;
    vk::Image image;
    Allocation memory;
    vk::DeviceMemory externalMemory;
    bool ownsImage = true;
    vk::UniqueImageView view;
    //! The views of the levels after the first, which a pass draws into.
    std::vector<vk::UniqueImageView> levelViews;
    vk::UniqueImageView sampledView;
    vk::UniqueImageView storageView;
    std::uint32_t sampledSlot = 0;
    std::uint32_t storageSlot = 0;
    vk::Format format = vk::Format::eUndefined;
    ImageFormat publicFormat = ImageFormat::Undefined;
    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t depth = 1;
    std::uint32_t mipLevels = 1;

    vk::ImageView viewOf(std::uint32_t level) const { return level == 0 ? *view : *levelViews[level - 1]; }
    std::uint32_t widthOf(std::uint32_t level) const { return std::max(width >> level, 1u); }
    std::uint32_t heightOf(std::uint32_t level) const { return std::max(height >> level, 1u); }
};

struct VulkanBindLayout final : BindLayout {
    vk::UniqueDescriptorSetLayout layout;
};

struct VulkanBindGroup final : BindGroup {
    ~VulkanBindGroup() override;

    std::shared_ptr<VulkanDevice> device;
    vk::DescriptorPool pool;
    vk::DescriptorSet set;
    std::vector<std::shared_ptr<Image>> images;
    std::vector<std::shared_ptr<Sampler>> samplers;
};

struct VulkanSampler final : Sampler {
    ~VulkanSampler() override;

    std::shared_ptr<VulkanDevice> device;
    vk::Sampler sampler;
    std::uint32_t slot = 0;
};

struct VulkanReadback final : Readback, std::enable_shared_from_this<VulkanReadback> {
    ~VulkanReadback() override;

    bool isReady() override;
    std::expected<std::span<const std::byte>, Error> read() override;

    std::shared_ptr<VulkanDevice> device;
    Allocation memory;
    Token token;
};

struct VulkanComputePipeline final : ComputePipeline {
    ~VulkanComputePipeline() override;

    std::expected<void, Error> wait() override { return state.wait(); }

    std::shared_ptr<VulkanDevice> device;
    vk::Pipeline pipeline;
    vk::PipelineLayout layout;
    CompileState state;
};

struct VulkanGraphicsPipeline final : GraphicsPipeline {
    ~VulkanGraphicsPipeline() override;

    std::expected<void, Error> wait() override { return state.wait(); }

    std::shared_ptr<VulkanDevice> device;
    vk::Pipeline pipeline;
    vk::PipelineLayout layout;
    CompileState state;
};

struct VulkanTimestampQuery final : TimestampQuery {
    ~VulkanTimestampQuery() override;

    double getMilliseconds() override;

    std::shared_ptr<VulkanDevice> device;
    vk::QueryPool pool;
    Queue queue = Queue::Graphics;
    double milliseconds = 0.0;
};

struct VulkanRayTracingPipeline;

struct VulkanCommandList final : CommandList {
    ~VulkanCommandList() override;

    void dispatch(const ComputePipeline& pipeline, DispatchSize groups, std::span<const std::byte> arguments) override;
    void dispatchIndirect(const ComputePipeline& pipeline, std::uint64_t groups, std::span<const std::byte> arguments) override;
    void beginConcurrent() override;
    void endConcurrent() override;
    void beginRender(const RenderTarget& target) override;
    void endRender(const RenderEnd& end) override;
    void setScissor(const Rect& rect) override;
    void setStencilReference(std::uint32_t reference) override;
    void bindGroup(std::uint32_t) override {}
    void draw(const GraphicsPipeline& pipeline, std::uint32_t vertexCount, std::uint32_t instanceCount, std::span<const std::byte> arguments) override;
    void drawIndexed(const GraphicsPipeline& pipeline, std::uint64_t indices, std::uint32_t indexCount, std::uint32_t instanceCount,
                     std::span<const std::byte> arguments) override;
    void drawIndirect(const GraphicsPipeline& pipeline, const IndirectDraw& draw, std::span<const std::byte> arguments) override;
    void copy(const Image& source, const Image& destination, const Rect& sourceRegion, std::uint32_t sourceLevel, std::uint32_t destinationLevel) override;
    void copy(std::uint64_t address, const Image& destination, std::uint32_t level) override;
    void upload(std::uint64_t address, std::span<const std::byte> data) override;
    void upload(const Image& destination, std::uint32_t level, std::span<const std::byte> texels) override;
    void download(std::uint64_t address, Readback& readback, std::size_t bytes) override;
    void beginTimestamp(TimestampQuery& query) override;
    void endTimestamp(TimestampQuery& query) override;
    void pushLabel(std::string_view name) override;
    void popLabel() override;

    void traceRays(const VulkanRayTracingPipeline& pipeline, const Shader& raygen, DispatchSize size, std::span<const std::byte> arguments);
    std::expected<Placement, Error> place(std::span<const std::byte> data);
    void pushRoot(std::span<const std::byte> arguments);
    bool bind(vk::PipelineBindPoint point, vk::Pipeline pipeline, vk::PipelineLayout layout, const BindLayouts& layouts);
    bool bindIndices(std::uint64_t address);
    void synchronize(vk::PipelineStageFlags2 stages, vk::PipelineStageFlags2 readStages = {});
    void synchronizeCopy(std::span<const CopyRange> reads, std::span<const CopyRange> writes);
    void finish();

    std::shared_ptr<VulkanDevice> device;
    std::uint64_t id = 0;
    bool closed = false;
    struct BoundState {
        vk::Pipeline pipeline;
        vk::PipelineLayout layout;
        std::array<std::shared_ptr<const BindGroup>, maxBindGroups> groups{};
    };
    std::array<BoundState, 3> bound{};
    vk::DeviceAddress boundRoot = ~vk::DeviceAddress{0};
    vk::DeviceAddress boundIndices = 0;
    CommandPool pool;
    std::vector<ArgumentChunk> chunks;
    std::vector<std::shared_ptr<VulkanReadback>> readbacks;
    //! Earlier lists of the queue may have written anything, so the first command waits for all of them.
    vk::PipelineStageFlags2 unsynchronized = vk::PipelineStageFlagBits2::eAllCommands;
    vk::PipelineStageFlags2 concurrentSource;
    vk::PipelineStageFlags2 concurrentWaiting;
    std::vector<CopyRange> copyReads;
    std::vector<CopyRange> copyWrites;
    //! Vulkan takes the resolve image and the store operations at the start of a pass, so a resolve that endRender gives runs in a short pass of its own, which drops the color when the pass does not keep it.
    vk::ImageView renderColor;
    vk::Rect2D renderArea;
};

struct VulkanAccelerationStructure final : AccelerationStructure {
    ~VulkanAccelerationStructure() override;

    std::expected<void, Error> refit(std::span<const TriangleGeometry> geometry) override;
    std::expected<void, Error> update(std::span<const InstanceRecord> records, const MotionRecords& motion) override;
    std::expected<void, Error> update(Ptr<InstanceRecord> records, std::uint32_t count) override;

    std::expected<void, Error> buildBottom(vk::BuildAccelerationStructureModeKHR mode, std::span<const uint4> deformWords);
    std::expected<void, Error> buildTop(vk::BuildAccelerationStructureModeKHR mode, std::span<const InstanceRecord> records, const MotionRecords& motion);
    std::expected<void, Error> buildTop(vk::BuildAccelerationStructureModeKHR mode, std::uint64_t records);
    void record(VulkanCommandList& list, vk::BuildAccelerationStructureModeKHR mode);
    void recordBoxes(VulkanCommandList& list) const;
    std::expected<void, Error> openUnitBox();

    std::shared_ptr<VulkanDevice> device;
    std::shared_ptr<const SoftwareBuildKernels> kernels;
    vk::AccelerationStructureKHR structure;
    Allocation storage;
    Allocation scratch;
    bool topLevel = false;
    bool updatable = false;
    vk::BuildAccelerationStructureFlagsKHR flags;
    std::vector<vk::AccelerationStructureGeometryKHR> geometries;
    std::vector<std::uint32_t> primitiveCounts;
    std::vector<TriangleGeometry> sources;
    Allocation boundsMemory;
    Allocation boxes;
    Allocation deformMemory;
    //! Per deforming triangle and key, its first corner and its two edges as three float4, which a timed query reads in one place.
    Allocation packed;
    //! The 16 bytes in front of a TLAS, which hold the address of its motion table.
    std::uint64_t prefix = 0;
    Allocation motionTable;
    Allocation motionRecords;
    Allocation unitBoxData;
    std::shared_ptr<VulkanAccelerationStructure> unitBox;
    std::map<std::pair<std::uint64_t, std::uint32_t>, std::shared_ptr<VulkanAccelerationStructure>> movingScenes;
};

enum class GroupKind : std::uint8_t { Raygen, Miss, Hit, Callable };

struct ShaderGroup {
    GroupKind kind = GroupKind::Raygen;
    Shader raygen;
};

struct VulkanRayTracingLibrary final : RayTracingLibrary {
    ~VulkanRayTracingLibrary() override;

    std::expected<void, Error> wait() override { return state.wait(); }

    std::shared_ptr<VulkanDevice> device;
    vk::Pipeline pipeline;
    std::vector<ShaderGroup> groups;
    bool usePipelineCache = true;
    CompileState state;
};

struct LinkedPipeline {
    ~LinkedPipeline();

    std::shared_ptr<VulkanDevice> device;
    vk::Pipeline pipeline;
    std::vector<std::shared_ptr<VulkanRayTracingLibrary>> libraries;
    std::vector<ShaderGroup> groups;
};

struct VulkanRayTracingPipeline final : RayTracingPipeline {
    ~VulkanRayTracingPipeline() override;

    void traceRays(CommandList& list, const Shader& raygen, DispatchSize size, std::span<const std::byte> arguments) const override;
    RayTracingPipelineResult relink(std::span<const std::uint32_t> hitGroups) const override;

    std::shared_ptr<VulkanDevice> device;
    std::shared_ptr<LinkedPipeline> linked;
    Allocation table;
    std::vector<std::pair<Shader, vk::StridedDeviceAddressRegionKHR>> raygenRegions;
    vk::StridedDeviceAddressRegionKHR missRegion;
    vk::StridedDeviceAddressRegionKHR hitRegion;
    vk::StridedDeviceAddressRegionKHR callableRegion;
};

struct AcquireSemaphore {
    vk::UniqueSemaphore semaphore;
    Token token;
};

struct VulkanSwapchain final : Swapchain {
    ~VulkanSwapchain() override;

    std::expected<void, Error> waitUntilReady() override;
    std::expected<std::optional<AcquiredImage>, Error> acquire(bool block) override;
    std::expected<void, Error> present(std::uint32_t index, std::uint32_t semaphoreIndex) override;
    void setPresentMode(PresentMode mode) override;
    void invalidate() override;

    std::expected<void, Error> rebuild();
    void retireChain();
    std::expected<bool, Error> waitForSlot(bool block);

    std::shared_ptr<VulkanDevice> device;
    SurfaceProvider* provider = nullptr;
    vk::UniqueSurfaceKHR surface;
    vk::UniqueSwapchainKHR swapchain;
    std::vector<std::shared_ptr<VulkanImage>> images;
    std::vector<bool> presented;
    std::vector<AcquireSemaphore> acquireSemaphores;
    std::vector<vk::UniqueSemaphore> presentSemaphores;
    std::uint32_t semaphoreCursor = 0;
    vk::Format vulkanFormat = vk::Format::eUndefined;
    vk::PresentModeKHR presentMode = vk::PresentModeKHR::eFifo;
    std::uint32_t maxFramesInFlight = 1;
    bool transparent = false;
    bool stale = true;
    std::deque<Token> inFlight;
    std::mutex mutex;
};

void recordImageBarrier(vk::CommandBuffer commands, vk::Image image, vk::ImageAspectFlags aspect, vk::ImageLayout from, vk::ImageLayout to);

}
