#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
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
#include <variant>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "NoorRHI/Core/Backend.h"
#include "NoorRHI/Core/RangeAllocator.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRHI/WebGpu/WebGpuBindings.h"

namespace NoorRHI::Backend {

//! The bindings of group 0 that an entry point uses.
using BindingSet = std::bitset<bindingCount>;

struct WebGpuShaderModule {
    wgpu::ShaderModule module;
    std::shared_ptr<const std::string> text;
};

//! The WGSL of a shader with the pools of the device, which any thread prepares before the thread of the device creates the module.
struct WebGpuPreparedShader {
    std::string text;
};

inline constexpr std::size_t argumentAlignment = 16;
inline constexpr std::uint64_t argumentWindowBytes = 4096;
inline constexpr std::uint64_t heapReservedBytes = textureTableAddress + std::uint64_t{textureTableCapacity} * 16;
//! The first heap holds the texture table of about 1 MiB and room for a small app; it grows when an app needs more.
inline constexpr std::array<std::uint64_t, 2> initialHeapBytes{2ull << 20, 64ull << 10};
inline constexpr std::uint64_t addressOffsetMask = 0xffffffffull;
inline constexpr std::uint64_t indirectSlotBytes = 16;

wgpu::TextureFormat getWebGpuFormat(ImageFormat format);
std::string toString(wgpu::StringView text);
std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment);

struct SampledPool {
    ImageFormat format = ImageFormat::Undefined;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t mipLevels = 0;
    bool atlas = false;
    wgpu::Texture texture;
    wgpu::TextureView view;
    std::uint32_t capacity = 0;
    std::uint32_t used = 0;
    std::vector<std::set<std::uint64_t>> freeNodes;
};

struct SampledSlot {
    std::uint32_t index = 0;
    std::uint32_t binding = 0;
    std::uint32_t layer = 0;
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t depth = 0;
    std::uint32_t levels = 1;
};

struct StoragePool {
    wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
    wgpu::Texture texture;
    wgpu::TextureView view;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t capacity = 0;
    std::uint32_t nextLayer = 0;
    std::vector<std::uint32_t> freeLayers;
    //! The size of the image in each layer; a free layer has zero.
    std::vector<std::array<std::uint32_t, 2>> extents;
};

struct TextureRegion {
    wgpu::Texture texture;
    std::uint32_t layer = 0;
    std::uint32_t x = 0;
    std::uint32_t y = 0;
};

struct BytePatch {
    std::uint32_t word = 0;
    std::uint32_t mask = 0;
    std::uint32_t value = 0;
    std::uint32_t padding = 0;
};

struct WebGpuImage;
struct WebGpuCommandList;
struct RecordedCommand;
struct WebGpuPlatform;
struct WebGpuTimestampQuery;

struct WebGpuBindLayout final : BindLayout {
    wgpu::BindGroupLayout layout;
};

struct WebGpuBindGroup final : BindGroup {
    wgpu::BindGroup group;
    std::vector<std::shared_ptr<const WebGpuImage>> images;
};

//! A pipeline binds group 0 with the sampled pools only when its shaders sample them, so the textures of its bind groups get the sampled texture limit of a stage.
struct GroupLayout {
    bool pools = true;
    BindLayouts groups;
};

struct GpuHeap {
    //! A paged heap keeps each page in its own buffer, because Firefox fails a single buffer of more than about 150 MB.
    std::vector<wgpu::Buffer> pages;
    RangeAllocator ranges;
};

struct WebGpuDevice final : Device, std::enable_shared_from_this<WebGpuDevice> {
    ~WebGpuDevice() override;

    std::expected<Token, Error> submit(CommandList& list, std::span<const Token> waits) override;
    std::expected<void, Error> wait(Token token) override;
    bool isFinished(Token token) override;
    std::expected<void, Error> waitIdle() override;

    std::expected<void, Error> open(const DeviceConfig& config);
    std::expected<std::uint64_t, Error> allocate(BufferMemory memory, std::uint64_t size, std::uint64_t alignment);
    void release(std::uint64_t address, std::uint64_t size);
    //! The queue runs uploads before work that is submitted later, so released memory waits until each command list that was open at the release is closed.
    void retire(std::function<void()> release);
    //! A list takes the vectors that the last closed list emptied, so recording a frame does not grow them again.
    std::uint64_t openList(WebGpuCommandList& list);
    void closeList(WebGpuCommandList& list);
    bool isPaged() const { return pageShift < 32; }
    std::uint64_t getPageBytes() const { return std::uint64_t{1} << pageShift; }
    //! Only the plain heap is paged.
    std::size_t getPage(std::uint64_t address) const { return (address >> 32) != 0 ? 0 : (address & addressOffsetMask) >> pageShift; }
    const wgpu::Buffer& getBuffer(std::uint64_t address) const { return heaps[address >> 32].pages[getPage(address)]; }
    std::uint64_t getBufferOffset(std::uint64_t address) const {
        return (address >> 32) != 0 ? address & addressOffsetMask : address & addressOffsetMask & (getPageBytes() - 1);
    }
    //! Visits each part of a heap range that lies in one buffer with the buffer, the offset in it, the offset in the range, and the size of the part.
    void forEachPage(std::uint64_t address, std::uint64_t size,
                     const std::function<void(const wgpu::Buffer&, std::uint64_t, std::uint64_t, std::uint64_t)>& visit) const;
    std::uint32_t getPageBinding(std::uint32_t page, bool writable) const;
    //! A paged device reads and writes the heap variables at bindings through accessors that pick the page of each word.
    std::expected<std::string, Error> pageHeap(std::string text, std::span<const std::uint32_t> bindings) const;
    std::expected<void, Error> download(std::uint64_t size, const std::function<void(const wgpu::CommandEncoder&, const wgpu::Buffer&)>& record,
                                        const std::function<void(std::span<const std::byte>)>& read);
    std::expected<Token, Error> submitCommands(const wgpu::CommandBuffer& commands);
    void lendSurface(WebGpuImage& image);
    std::expected<void, Error> waitFuture(wgpu::Future future);
    std::expected<void, Error> takeError();
    void recordError(ErrorCode code, const std::string& message);
    void pushErrorScope();
    std::expected<void, Error> popErrorScope(std::string_view operation);

    //! A target shadow is the sampled copy of a render target, which gets a pool of its exact size when it is larger than an atlas page.
    std::expected<SampledSlot, Error> allocateSampled(ImageFormat format, std::uint32_t width, std::uint32_t height, std::uint32_t mipLevels, bool targetShadow);
    void releaseSampled(const SampledSlot& slot);
    std::expected<std::uint32_t, Error> allocateStorageLayer(std::uint32_t binding, std::uint32_t width, std::uint32_t height);
    void releaseStorageLayer(std::uint32_t binding, std::uint32_t layer);
    TextureRegion getPrimary(const WebGpuImage& image) const;
    TextureRegion getSampled(const WebGpuImage& image) const;
    //! The images in the storage pools of written now have stale sampled copies.
    void markWritten(const BindingSet& written);
    bool hasStaleShadows(const BindingSet& sampled) const;
    //! Copies the stale images whose sampled pool is in sampled to their sampled copies.
    void refreshShadows(const wgpu::CommandEncoder& encoder, const BindingSet& sampled);
    void updateBindGroups();
    std::expected<wgpu::RenderPipeline, Error> getBlitPipeline(wgpu::TextureFormat format);
    std::expected<wgpu::RenderPipeline, Error> getMipPipeline(wgpu::TextureFormat format);
    bool isRenderable(ImageFormat format) const;
    bool isFilterable(ImageFormat format) const;
    std::expected<std::shared_ptr<const WebGpuBindLayout>, Error> getBindLayout(std::span<const BindingKind> kinds);
    std::expected<BindLayouts, Error> getBindLayouts(const std::array<std::span<const BindingKind>, maxBindGroups>& kinds);
    std::expected<wgpu::PipelineLayout, Error> createPipelineLayout(bool compute, const GroupLayout& layout);

    std::unique_ptr<WebGpuPlatform> platform;
    wgpu::Instance instance;
    wgpu::Adapter adapter;
    wgpu::Device device;
    wgpu::Queue queue;
    wgpu::Limits limits;
    bool presentation = false;
    bool timestamps = false;
    bool float32Filterable = false;
    bool componentSwizzle = false;
    bool formatsTier1 = false;
    bool rg11b10Renderable = false;
    bool depthStencil = false;
    bool multiDrawIndirect = false;
    bool indirectDraws = false;
    bool storageImages = false;
    std::array<PoolBindings, sampledPoolBindings.size()> sampledRanges = sampledPoolBindings;

    std::recursive_mutex mutex;
    std::array<GpuHeap, 2> heaps;
    std::uint64_t heapLimit = 0;
    std::uint32_t pageShift = 32;
    std::uint32_t maxPages = 1;
    //! The page bindings without a page hold one small buffer each, since two writable bindings of one buffer alias.
    std::vector<wgpu::Buffer> missingPages;
    //! A texel row that crosses a page reaches its image through this buffer.
    wgpu::Buffer rowScratch;
    wgpu::Buffer staging;
    wgpu::Buffer argumentBuffer;
    wgpu::Buffer indirect;
    wgpu::Buffer drawScratch;

    wgpu::BindGroupLayout computeGroupLayout;
    wgpu::BindGroupLayout renderGroupLayout;
    wgpu::BindGroupLayout argumentGroupLayout;
    wgpu::PipelineLayout computeLayout;
    wgpu::PipelineLayout renderLayout;
    wgpu::BindGroup computeGroup;
    wgpu::BindGroup renderGroup;
    wgpu::BindGroupLayout plainComputeGroupLayout;
    wgpu::BindGroupLayout plainRenderGroupLayout;
    wgpu::BindGroup plainComputeGroup;
    wgpu::BindGroup plainRenderGroup;
    wgpu::BindGroupLayout emptyGroupLayout;
    wgpu::BindGroup emptyGroup;
    std::map<std::vector<BindingKind>, std::shared_ptr<const WebGpuBindLayout>> bindLayouts;
    wgpu::BindGroup argumentGroup;
    std::uint64_t version = 1;
    bool trimPending = false;
    std::uint64_t groupVersion = 0;

    std::array<SampledPool, bindingCount> sampledPools;
    std::array<StoragePool, storagePoolBindings.count> storagePools;
    std::array<wgpu::TextureView, sampledPoolBindings.size()> emptySampled;
    std::array<wgpu::TextureView, storagePoolBindings.count> emptyStorage;
    //! The one sampler of every texture sample; see tools/generate_webgpu_bindings.py.
    wgpu::Sampler sampler;
    std::set<WebGpuImage*> shadowedImages;
    std::vector<std::uint32_t> freeTextureIndices;
    std::uint32_t nextTextureIndex = 1;

    wgpu::BindGroupLayout blitGroupLayout;
    wgpu::PipelineLayout blitLayout;
    wgpu::ShaderModule blitModule;
    wgpu::Sampler blitSampler;
    std::map<wgpu::TextureFormat, wgpu::RenderPipeline> blitPipelines;
    wgpu::BindGroupLayout mipGroupLayout;
    wgpu::PipelineLayout mipLayout;
    wgpu::ShaderModule mipModule;
    std::map<wgpu::TextureFormat, wgpu::RenderPipeline> mipPipelines;
    //! One WGSL module serves every pipeline of a Slang source; the key is the code, since a shader built at run time can reuse an address.
    std::map<std::string, WebGpuShaderModule, std::less<>> shaderModules;
    //! emdawnwebgpu keeps the modules in the JavaScript of the device's thread, so prepareShader keeps only the WGSL until that thread creates the module.
    std::map<std::string, WebGpuPreparedShader, std::less<>> preparedShaders;
    wgpu::ComputePipeline patchPipeline;
    wgpu::BindGroupLayout countGroupLayout;
    wgpu::ComputePipeline countPipeline;

    std::uint64_t nextListId = 1;
    std::set<std::uint64_t> openLists;
    std::vector<RecordedCommand> spareCommands;
    std::vector<std::byte> spareArguments;
    std::vector<std::byte> spareUploads;
    std::deque<std::pair<std::uint64_t, std::function<void()>>> retired;
    std::uint64_t submitted = 0;
    std::atomic<std::uint64_t> completed = 0;
    std::deque<std::pair<std::uint64_t, wgpu::Future>> pending;
    std::mutex errorMutex;
    std::optional<Error> deviceError;

private:
    std::expected<void, Error> createAdapter(const std::filesystem::path& pipelineDirectory);
    std::expected<void, Error> createDevice(const DeviceConfig& config);
    std::expected<void, Error> createLayouts();
    std::expected<void, Error> createEmptyResources();
    std::expected<void, Error> growHeap(BufferMemory memory, std::uint64_t required);
    std::expected<void, Error> resizeHeap(BufferMemory memory, std::uint64_t size);
    std::expected<void, Error> resizePages(std::size_t count);
    std::expected<void, Error> growSampledPool(SampledPool& pool);
    std::expected<void, Error> resizeSampledPool(SampledPool& pool, std::uint32_t capacity);
    std::expected<std::uint64_t, Error> allocateNode(SampledPool& pool, std::uint32_t depth);
    std::expected<void, Error> resizeStoragePool(StoragePool& pool, std::uint32_t width, std::uint32_t height, std::uint32_t capacity);
    //! Each heap and pool shrinks to what its live allocations need, so a resize or a closed scene gives its memory back.
    std::expected<void, Error> trim();
    std::expected<void, Error> trimStoragePool(StoragePool& pool);
    std::expected<void, Error> trimSampledPool(SampledPool& pool);
    std::expected<void, Error> replay(const WebGpuCommandList& list, const wgpu::CommandEncoder& encoder,
                                      std::vector<std::shared_ptr<WebGpuTimestampQuery>>& ended);
    void reserve(wgpu::Buffer& buffer, std::uint64_t size, wgpu::BufferUsage usage);
    void reap();
    void releaseRetired();
};

struct WebGpuBuffer final : Buffer {
    ~WebGpuBuffer() override;

    std::expected<void, Error> clear() override;
    std::expected<void, Error> upload(std::span<const std::byte> data, std::size_t offset) override;
    std::expected<void, Error> download(std::span<std::byte> destination, std::size_t offset) override;

    std::shared_ptr<WebGpuDevice> device;
    std::uint64_t size = 0;
};

struct WebGpuImage final : Image, std::enable_shared_from_this<WebGpuImage> {
    ~WebGpuImage() override;

    std::expected<void, Error> upload(std::span<const std::byte> levels, std::uint32_t levelCount) override;
    std::expected<void, Error> download(std::uint32_t x, std::uint32_t y, std::uint32_t regionWidth, std::uint32_t regionHeight, std::uint32_t level,
                                        std::span<std::byte> destination) override;

    std::expected<void, Error> generateLevels(const TextureRegion& region, std::uint32_t firstLevel, std::uint32_t levelCount);
    bool isShadowed() const { return sampled.binding != 0 && (texture || storageBinding != 0); }
    //! An image in a sampled pool has the levels that its slot holds.
    std::uint32_t getPrimaryLevels() const { return texture || storageBinding != 0 ? mipLevels : sampled.levels; }
    bool needsShadowRefresh(const BindingSet& sampledPools) const { return shadowStale && sampledPools[sampled.binding]; }
    //! The view of one level of a region; it stays until the region moves, so a render pass does not make a new view each frame.
    const wgpu::TextureView& viewOf(const TextureRegion& region, std::uint32_t level = 0) const;
    std::uint32_t widthOf(std::uint32_t level) const { return std::max(width >> level, 1u); }
    std::uint32_t heightOf(std::uint32_t level) const { return std::max(height >> level, 1u); }
    //! The view of the whole own texture that a bind group reads.
    wgpu::TextureView createGroupView() const;

    std::shared_ptr<WebGpuDevice> device;
    wgpu::Texture texture;
    //! A swapchain frame lends its texture, so only an image that made its texture destroys it.
    bool ownsTexture = false;
    wgpu::TextureFormat nativeFormat = wgpu::TextureFormat::Undefined;
    ImageFormat format = ImageFormat::Undefined;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t mipLevels = 1;
    std::uint32_t samples = 1;
    SampledSlot sampled;
    std::uint32_t storageBinding = 0;
    std::uint32_t storageLayer = 0;
    bool shadowStale = false;
    mutable wgpu::Texture viewTexture;
    mutable std::uint32_t viewLayer = 0;
    mutable std::vector<wgpu::TextureView> views;
    //! A swapchain frame takes the surface texture only when its commands replay, because the texture ends when control returns to the browser.
    wgpu::Surface surface;
    bool surfaceShown = false;
    bool surfaceSuboptimal = false;
};

struct WebGpuSampler final : Sampler {
    wgpu::Sampler sampler;
};

struct WebGpuCompilation {
    std::shared_ptr<WebGpuDevice> device;
    wgpu::Future future;
    std::mutex mutex;
    bool finished = false;
    std::optional<Error> error;
};

struct WebGpuComputePipeline final : ComputePipeline, std::enable_shared_from_this<WebGpuComputePipeline> {
    void poll() override;
    std::expected<void, Error> wait() override;

    wgpu::ComputePipeline pipeline;
    BindingSet bindings;
    bool pools = true;
    WebGpuCompilation compilation;
};

struct WebGpuGraphicsPipeline final : GraphicsPipeline, std::enable_shared_from_this<WebGpuGraphicsPipeline> {
    void poll() override;
    std::expected<void, Error> wait() override;

    wgpu::RenderPipeline pipeline;
    bool pools = true;
    WebGpuCompilation compilation;
};

struct MapState {
    std::atomic<bool> finished = false;
    wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
    std::string message;
};

struct WebGpuReadback final : Readback, std::enable_shared_from_this<WebGpuReadback> {
    bool isReady() override;
    std::expected<std::span<const std::byte>, Error> read() override;

    std::shared_ptr<WebGpuDevice> device;
    wgpu::Buffer buffer;
    std::uint64_t head = 0;
    bool recorded = false;
    wgpu::Future future;
    std::shared_ptr<MapState> map;
};

constexpr std::uint32_t timestampBeginSlot = 0;
constexpr std::uint32_t timestampEndSlot = 1;
constexpr std::uint32_t timestampScratchBeginSlot = 2;
constexpr std::uint32_t timestampScratchEndSlot = 3;
constexpr std::uint32_t timestampSlotCount = 4;

struct WebGpuTimestampQuery final : TimestampQuery, std::enable_shared_from_this<WebGpuTimestampQuery> {
    double getMilliseconds() override;

    std::shared_ptr<WebGpuDevice> device;
    wgpu::QuerySet querySet;
    wgpu::Buffer resolve;
    wgpu::Buffer readback;
    std::atomic<bool> mapping = false;
    std::atomic<double> milliseconds = 0.0;
};

struct DispatchCommand {
    std::shared_ptr<const WebGpuComputePipeline> pipeline;
    DispatchSize groups;
    std::uint64_t indirect = 0;
    std::uint32_t root = 0;
};

struct ConcurrentCommand {
    bool begin = false;
};

struct CountJob {
    std::uint32_t root = 0;
    std::uint32_t maxDraws = 0;
};

struct RenderColor {
    std::shared_ptr<WebGpuImage> color;
    std::shared_ptr<WebGpuImage> resolve;
};

struct BeginRenderCommand {
    std::shared_ptr<WebGpuImage> color;
    std::shared_ptr<WebGpuImage> depth;
    std::shared_ptr<WebGpuImage> resolve;
    std::vector<RenderColor> moreColors;
    bool clear = true;
    float4 clearColor;
    float clearDepth = 1.0f;
    std::uint32_t clearStencil = 0;
    bool keepColor = true;
    bool keepDepth = true;
    bool loadDepth = false;
    std::uint32_t level = 0;
    std::shared_ptr<WebGpuTimestampQuery> beginQuery;
    std::shared_ptr<WebGpuTimestampQuery> endQuery;
    std::vector<CountJob> counts;
};

struct EndRenderCommand {};

struct ScissorCommand {
    Rect rect;
};

struct StencilReferenceCommand {
    std::uint32_t reference = 0;
};

struct DrawCommand {
    std::shared_ptr<const WebGpuGraphicsPipeline> pipeline;
    std::uint32_t elementCount = 0;
    std::uint32_t instanceCount = 0;
    std::uint64_t indices = 0;
    std::uint64_t indirect = 0;
    std::uint32_t drawCount = 0;
    bool scratch = false;
    std::uint32_t root = 0;
};

struct CopyCommand {
    std::shared_ptr<const WebGpuImage> source;
    std::shared_ptr<WebGpuImage> destination;
    Rect region;
    std::uint32_t sourceLevel = 0;
    std::uint32_t destinationLevel = 0;
};

struct BufferCopyCommand {
    std::uint64_t address = 0;
    std::shared_ptr<WebGpuImage> destination;
    std::uint32_t level = 0;
};

struct ImageUploadCommand {
    std::shared_ptr<WebGpuImage> destination;
    std::uint32_t level = 0;
    std::uint64_t stagingOffset = 0;
};

struct UploadCommand {
    std::uint64_t address = 0;
    std::uint64_t stagingOffset = 0;
    std::uint64_t size = 0;
};

struct DownloadCommand {
    std::shared_ptr<WebGpuReadback> readback;
    std::uint64_t address = 0;
    std::uint64_t size = 0;
};

struct PatchCommand {
    std::uint32_t root = 0;
};

struct TimestampCommand {
    std::shared_ptr<WebGpuTimestampQuery> query;
    bool end = false;
};

struct LabelCommand {
    std::string name;
    bool pop = false;
};

struct BindGroupCommand {
    std::uint32_t index = 0;
    std::shared_ptr<const WebGpuBindGroup> group;
};

struct RecordedCommand : std::variant<DispatchCommand, ConcurrentCommand, BeginRenderCommand, EndRenderCommand, ScissorCommand, StencilReferenceCommand,
                                      DrawCommand, CopyCommand, BufferCopyCommand, ImageUploadCommand, UploadCommand, DownloadCommand, PatchCommand, TimestampCommand, LabelCommand,
                                      BindGroupCommand> {
    using variant::variant;
};

struct WebGpuCommandList final : CommandList {
    ~WebGpuCommandList() override;

    void dispatch(const ComputePipeline& pipeline, DispatchSize groups, std::span<const std::byte> arguments) override;
    void dispatchIndirect(const ComputePipeline& pipeline, std::uint64_t groups, std::span<const std::byte> arguments) override;
    void beginConcurrent() override;
    void endConcurrent() override;
    void beginRender(const RenderTarget& target) override;
    void endRender(const RenderEnd& end) override;
    void setScissor(const Rect& rect) override;
    void setStencilReference(std::uint32_t reference) override;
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
    void bindGroup(std::uint32_t index) override;

    std::uint32_t place(std::span<const std::byte> data);
    void patch(std::uint64_t address, std::span<const std::byte> data);

    std::shared_ptr<WebGpuDevice> device;
    std::uint64_t id = 0;
    bool closed = false;
    std::vector<RecordedCommand> commands;
    std::vector<std::byte> arguments;
    std::vector<std::byte> uploads;
    std::uint32_t indirectDispatches = 0;
    std::uint64_t drawScratchBytes = 0;
    std::size_t renderBegin = 0;
    std::vector<std::shared_ptr<WebGpuReadback>> readbacks;
};

struct WebGpuSwapchain final : Swapchain {
    std::expected<void, Error> waitUntilReady() override;
    std::expected<std::optional<AcquiredImage>, Error> acquire(bool block) override;
    std::expected<void, Error> present(std::uint32_t index, std::uint32_t semaphoreIndex) override;
    void setPresentMode(PresentMode mode) override;
    void invalidate() override;

    std::expected<void, Error> configure();
    std::expected<bool, Error> waitForSlot(bool block);

    std::shared_ptr<WebGpuDevice> device;
    SurfaceProvider* provider = nullptr;
    wgpu::Surface surface;
    wgpu::TextureFormat nativeFormat = wgpu::TextureFormat::Undefined;
    std::weak_ptr<WebGpuImage> lent;
    bool configured = false;
    std::uint32_t maxFramesInFlight = 1;
    bool transparent = false;
    bool stale = true;
    bool acquired = false;
    std::uint32_t generation = 0;
    std::deque<Token> inFlight;
    std::mutex mutex;
};

}
