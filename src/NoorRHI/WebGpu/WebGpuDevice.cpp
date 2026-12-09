#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <utility>
#include <random>
#include <string>

#if defined(__EMSCRIPTEN__)
#include <emscripten/em_js.h>
#else
#include <dawn/native/DawnNative.h>
#include <dawn/platform/DawnPlatform.h>
#endif

#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI::Backend {

#if defined(__EMSCRIPTEN__)
//! The browser keeps its own shader cache.
struct WebGpuPlatform {};
#else
//! Each entry is a file named by the key hash that holds the key size, the key and the data, so a hash collision reads as a miss.
class WebGpuBlobCache final : public dawn::platform::CachingInterface {
public:
    explicit WebGpuBlobCache(std::filesystem::path folder) : directory(std::move(folder)), writerId(std::random_device{}()) {}

    std::size_t FindKey(const std::span<const std::byte> key) override { return read(key, {}); }
    std::size_t LoadData(const std::span<const std::byte> key, const std::span<std::byte> destination) override { return read(key, destination); }

    void StoreData(const std::span<const std::byte> key, const std::span<const std::byte> data) override {
        const std::filesystem::path path = getPath(key);
        const std::filesystem::path partial = path.string() + "." + std::to_string(writerId) + "." + std::to_string(nextWrite++) + ".partial";
        {
            std::ofstream file(partial, std::ios::binary | std::ios::trunc);
            const std::uint64_t keySize = key.size();
            file.write(reinterpret_cast<const char*>(&keySize), sizeof(keySize));
            file.write(reinterpret_cast<const char*>(key.data()), static_cast<std::streamsize>(key.size()));
            file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            if (!file)
                return;
        }
        std::error_code error;
        std::filesystem::rename(partial, path, error);
    }

private:
    std::filesystem::path getPath(const std::span<const std::byte> key) const {
        std::uint64_t hash = 14695981039346656037ull;
        for (const std::byte value : key)
            hash = (hash ^ static_cast<std::uint64_t>(value)) * 1099511628211ull;
        char name[17];
        std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
        return directory / name;
    }

    std::size_t read(const std::span<const std::byte> key, const std::span<std::byte> destination) const {
        std::ifstream file(getPath(key), std::ios::binary | std::ios::ate);
        if (!file)
            return 0;
        const std::uint64_t fileSize = static_cast<std::uint64_t>(file.tellg());
        std::uint64_t keySize = 0;
        file.seekg(0);
        file.read(reinterpret_cast<char*>(&keySize), sizeof(keySize));
        if (!file || keySize != key.size() || fileSize < sizeof(keySize) + keySize)
            return 0;
        std::vector<std::byte> stored(keySize);
        file.read(reinterpret_cast<char*>(stored.data()), static_cast<std::streamsize>(keySize));
        if (!file || !std::ranges::equal(stored, key))
            return 0;
        const std::size_t dataSize = fileSize - sizeof(keySize) - keySize;
        if (destination.empty())
            return dataSize;
        if (destination.size() < dataSize)
            return 0;
        file.read(reinterpret_cast<char*>(destination.data()), static_cast<std::streamsize>(dataSize));
        return file ? dataSize : 0;
    }

    std::filesystem::path directory;
    std::uint64_t writerId;
    std::atomic<std::uint64_t> nextWrite = 0;
};

struct WebGpuPlatform final : dawn::platform::Platform {
    explicit WebGpuPlatform(const std::filesystem::path& directory) : cache(directory) {}
    dawn::platform::CachingInterface* GetCachingInterface() override { return &cache; }

    WebGpuBlobCache cache;
};
#endif

namespace {

constexpr wgpu::ShaderStage renderStages = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
constexpr wgpu::BufferUsage heapUsage =
    wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Indirect | wgpu::BufferUsage::Index;
constexpr std::array<const char*, 2> heapLabels{"NoorRHI heap", "NoorRHI atomics"};
constexpr wgpu::BufferUsage argumentUsage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
constexpr std::uint64_t argumentBufferBytes = 64 * 1024;
#if defined(__EMSCRIPTEN__)
//! Firefox fails a buffer or texture of more than about 150 MB, so a page of 32 MiB stays below it.
constexpr std::uint32_t pagedHeapShift = 25;
constexpr std::uint32_t maxHeapPages = 32;
//! The atomics, the arguments and the buffers of the bind groups of an app keep this many storage buffers of a stage.
constexpr std::uint32_t otherStorageBuffers = 8;
//! A browser that fails one buffer of this size gets a paged heap.
constexpr std::uint64_t largeBufferBytes = 256ull << 20;
#endif
//! Timestamps only measure, so a device takes them whenever the adapter has them.
constexpr std::array optionalFeatures{wgpu::FeatureName::Float32Filterable,
                                      wgpu::FeatureName::TextureCompressionBC,
                                      wgpu::FeatureName::TextureComponentSwizzle,
                                      wgpu::FeatureName::TextureFormatsTier1,
                                      wgpu::FeatureName::TextureFormatsTier2,
                                      wgpu::FeatureName::RG11B10UfloatRenderable,
                                      wgpu::FeatureName::Depth32FloatStencil8,
                                      wgpu::FeatureName::Subgroups,
                                      wgpu::FeatureName::ShaderF16};
constexpr std::array indirectFeatures{wgpu::FeatureName::IndirectFirstInstance, wgpu::FeatureName::MultiDrawIndirect};
constexpr std::array poolSampleTypes{wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat, wgpu::TextureSampleType::Uint};
constexpr std::array emptySampledFormats{wgpu::TextureFormat::RGBA8Unorm, wgpu::TextureFormat::R32Float, wgpu::TextureFormat::R32Uint};
constexpr std::array storageFormats{wgpu::TextureFormat::RGBA8Unorm, wgpu::TextureFormat::RGBA16Float, wgpu::TextureFormat::R32Float,
                                    wgpu::TextureFormat::R32Uint,    wgpu::TextureFormat::RGBA32Float, wgpu::TextureFormat::R16Float,
                                    wgpu::TextureFormat::R8Unorm};
static_assert(storageFormats.size() == storagePoolBindings.count);

constexpr std::string_view blitSource = R"(
@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var<uniform> transform : vec4f;

struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
};

@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment fn fragmentMain(input : Varyings) -> @location(0) vec4f {
    let half = 0.5 / vec2f(textureDimensions(source));
    let uv = clamp(transform.xy + input.uv * transform.zw, transform.xy + half, transform.xy + transform.zw - half);
    return textureSampleLevel(source, linearSampler, uv, 0.0);
}
)";

constexpr std::string_view mipSource = R"(
@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<uniform> origins : array<vec4u, 2>;

@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
}

@fragment fn fragmentMain(@builtin(position) position : vec4f) -> @location(0) vec4f {
    let texel = (vec2u(position.xy) - origins[0].xy) * 2u;
    var sum = vec4f(0.0);
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            sum += textureLoad(source, origins[0].zw + min(texel + vec2u(x, y), origins[1].xy), 0);
        }
    }
    return sum * 0.25;
}
)";

constexpr std::string_view patchSource = R"(
@binding(0) @group(0) var<storage, read_write> heap : array<u32>;
@group(1) @binding(0) var<storage, read> bytePatch : vec4u;

@compute @workgroup_size(1) fn main() {
    heap[bytePatch.x] = (heap[bytePatch.x] & ~bytePatch.y) | (bytePatch.z & bytePatch.y);
}
)";

constexpr std::string_view countSource = R"(
@binding(0) @group(0) var<storage, read> heap : array<u32>;
@group(0) @binding(1) var<storage, read> atomics : array<u32>;
@group(0) @binding(2) var<storage, read_write> scratch : array<u32>;
@group(1) @binding(0) var<storage, read> job : vec4u;

fn load(word : u32, inAtomics : bool) -> u32 {
    if (inAtomics) {
        return atomics[word];
    }
    return heap[word];
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= (job.w & 0x1fffffffu)) {
        return;
    }
    let stride = select(4u, 5u, (job.w >> 31u) != 0u);
    let input = job.x + id.x * stride;
    let output = job.z + id.x * stride;
    for (var word = 0u; word < stride; word++) {
        scratch[output + word] = load(input + word, ((job.w >> 30u) & 1u) != 0u);
    }
    if (id.x >= load(job.y, ((job.w >> 29u) & 1u) != 0u)) {
        scratch[output + 1u] = 0u;
    }
}
)";

wgpu::ShaderModule createWgslModule(const wgpu::Device& device, const std::string_view source) {
    wgpu::ShaderSourceWGSL wgsl;
    wgsl.code = source;
    const wgpu::ShaderModuleDescriptor descriptor{.nextInChain = &wgsl};
    return device.CreateShaderModule(&descriptor);
}

wgpu::BindGroupLayoutEntry makeBufferEntry(const std::uint32_t binding, const wgpu::ShaderStage visibility, const wgpu::BufferBindingType type) {
    wgpu::BindGroupLayoutEntry entry{.binding = binding, .visibility = visibility};
    entry.buffer.type = type;
    return entry;
}

wgpu::BindGroupLayoutEntry makeTextureEntry(const std::uint32_t binding, const wgpu::ShaderStage visibility, const wgpu::TextureSampleType type) {
    wgpu::BindGroupLayoutEntry entry{.binding = binding, .visibility = visibility};
    entry.texture.sampleType = type;
    entry.texture.viewDimension = wgpu::TextureViewDimension::e2DArray;
    return entry;
}

wgpu::BindGroupLayoutEntry makeSamplerEntry(const std::uint32_t binding, const wgpu::ShaderStage visibility) {
    wgpu::BindGroupLayoutEntry entry{.binding = binding, .visibility = visibility};
    entry.sampler.type = wgpu::SamplerBindingType::Filtering;
    return entry;
}

wgpu::BindGroupLayoutEntry makeStorageEntry(const std::uint32_t binding, const wgpu::TextureFormat format) {
    wgpu::BindGroupLayoutEntry entry{.binding = binding, .visibility = wgpu::ShaderStage::Compute};
    entry.storageTexture.access = wgpu::StorageTextureAccess::ReadWrite;
    entry.storageTexture.format = format;
    entry.storageTexture.viewDimension = wgpu::TextureViewDimension::e2DArray;
    return entry;
}

void appendSharedEntries(std::vector<wgpu::BindGroupLayoutEntry>& entries, const std::span<const PoolBindings> ranges, const wgpu::ShaderStage visibility) {
    for (std::size_t kind = 0; kind < ranges.size(); ++kind)
        for (std::uint32_t index = 0; index < ranges[kind].count; ++index)
            entries.push_back(makeTextureEntry(ranges[kind].first + index, visibility, poolSampleTypes[kind]));
    entries.push_back(makeSamplerEntry(samplerBinding, visibility));
}

std::size_t getPoolKind(const std::uint32_t binding) {
    for (std::size_t kind = 0; kind < sampledPoolBindings.size(); ++kind)
        if (binding >= sampledPoolBindings[kind].first && binding < sampledPoolBindings[kind].first + sampledPoolBindings[kind].count)
            return kind;
    return 0;
}

}

wgpu::TextureFormat getWebGpuFormat(const ImageFormat format) {
    switch (format) {
    case ImageFormat::Undefined:
        return wgpu::TextureFormat::Undefined;
    case ImageFormat::Rgba8Unorm:
        return wgpu::TextureFormat::RGBA8Unorm;
    case ImageFormat::Bgra8Unorm:
        return wgpu::TextureFormat::BGRA8Unorm;
    case ImageFormat::Rgba32Float:
        return wgpu::TextureFormat::RGBA32Float;
    case ImageFormat::Rgba16Float:
        return wgpu::TextureFormat::RGBA16Float;
    case ImageFormat::R32Uint:
        return wgpu::TextureFormat::R32Uint;
    case ImageFormat::R32Float:
        return wgpu::TextureFormat::R32Float;
    case ImageFormat::D32Float:
        return wgpu::TextureFormat::Depth32Float;
    case ImageFormat::D32FloatS8Uint:
        return wgpu::TextureFormat::Depth32FloatStencil8;
    case ImageFormat::S8Uint:
        return wgpu::TextureFormat::Stencil8;
    case ImageFormat::R8Unorm:
        return wgpu::TextureFormat::R8Unorm;
    case ImageFormat::L8Unorm:
        return wgpu::TextureFormat::R8Unorm;
    case ImageFormat::L8Srgb:
        return wgpu::TextureFormat::Undefined;
    case ImageFormat::Rg8Unorm:
        return wgpu::TextureFormat::RG8Unorm;
    case ImageFormat::Rgba8Srgb:
        return wgpu::TextureFormat::RGBA8UnormSrgb;
    case ImageFormat::Bgra8Srgb:
        return wgpu::TextureFormat::BGRA8UnormSrgb;
    case ImageFormat::R16Unorm:
        return wgpu::TextureFormat::R16Unorm;
    case ImageFormat::Rg16Unorm:
        return wgpu::TextureFormat::RG16Unorm;
    case ImageFormat::Rgba16Unorm:
        return wgpu::TextureFormat::RGBA16Unorm;
    case ImageFormat::R16Float:
        return wgpu::TextureFormat::R16Float;
    case ImageFormat::Rg16Float:
        return wgpu::TextureFormat::RG16Float;
    case ImageFormat::Rg32Float:
        return wgpu::TextureFormat::RG32Float;
    case ImageFormat::A2b10g10r10Unorm:
        return wgpu::TextureFormat::RGB10A2Unorm;
    case ImageFormat::B10g11r11Float:
        return wgpu::TextureFormat::RG11B10Ufloat;
    case ImageFormat::E5b9g9r9Ufloat:
        return wgpu::TextureFormat::RGB9E5Ufloat;
    case ImageFormat::Bc1Unorm:
        return wgpu::TextureFormat::BC1RGBAUnorm;
    case ImageFormat::Bc1Srgb:
        return wgpu::TextureFormat::BC1RGBAUnormSrgb;
    case ImageFormat::Bc2Unorm:
        return wgpu::TextureFormat::BC2RGBAUnorm;
    case ImageFormat::Bc2Srgb:
        return wgpu::TextureFormat::BC2RGBAUnormSrgb;
    case ImageFormat::Bc3Unorm:
        return wgpu::TextureFormat::BC3RGBAUnorm;
    case ImageFormat::Bc3Srgb:
        return wgpu::TextureFormat::BC3RGBAUnormSrgb;
    case ImageFormat::Bc4Unorm:
        return wgpu::TextureFormat::BC4RUnorm;
    case ImageFormat::Bc5Unorm:
        return wgpu::TextureFormat::BC5RGUnorm;
    case ImageFormat::Bc6hUfloat:
        return wgpu::TextureFormat::BC6HRGBUfloat;
    case ImageFormat::Bc6hSfloat:
        return wgpu::TextureFormat::BC6HRGBFloat;
    case ImageFormat::Bc7Unorm:
        return wgpu::TextureFormat::BC7RGBAUnorm;
    case ImageFormat::Bc7Srgb:
        return wgpu::TextureFormat::BC7RGBAUnormSrgb;
    }
    return wgpu::TextureFormat::Undefined;
}

bool WebGpuDevice::isRenderable(const ImageFormat format) const {
    switch (format) {
    case ImageFormat::Rgba8Unorm:
    case ImageFormat::Bgra8Unorm:
    case ImageFormat::Rgba8Srgb:
    case ImageFormat::Bgra8Srgb:
    case ImageFormat::Rgba16Float:
    case ImageFormat::Rgba32Float:
    case ImageFormat::R32Uint:
    case ImageFormat::R32Float:
    case ImageFormat::R8Unorm:
    case ImageFormat::Rg8Unorm:
    case ImageFormat::R16Float:
    case ImageFormat::Rg16Float:
    case ImageFormat::Rg32Float:
    case ImageFormat::A2b10g10r10Unorm:
        return true;
    case ImageFormat::R16Unorm:
    case ImageFormat::Rg16Unorm:
    case ImageFormat::Rgba16Unorm:
        return formatsTier1;
    case ImageFormat::B10g11r11Float:
        return formatsTier1 || rg11b10Renderable;
    default:
        return false;
    }
}

bool WebGpuDevice::isFilterable(const ImageFormat format) const {
    const FormatInfo info = getFormatInfo(format);
    if (info.integer || info.depth)
        return false;
    const bool float32 = format == ImageFormat::R32Float || format == ImageFormat::Rg32Float || format == ImageFormat::Rgba32Float;
    return !float32 || float32Filterable;
}

std::string toString(const wgpu::StringView text) {
    if (!text.data)
        return {};
    return text.length == wgpu::kStrlen ? std::string(text.data) : std::string(text.data, text.length);
}

std::uint64_t alignUp(const std::uint64_t value, const std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

namespace {

//! The descriptor points into the features and the limits, so the three live together.
struct WebGpuDeviceRequest {
    std::vector<wgpu::FeatureName> features;
    wgpu::Limits limits;
    wgpu::DeviceDescriptor descriptor;

    //! Without needs the device has the WebGPU defaults, which every browser gives, so a page holds no more than it uses.
    WebGpuDeviceRequest(const wgpu::Adapter& adapter, const DeviceNeeds& needs) {
        const auto take = [&](const wgpu::FeatureName feature) {
            if (adapter.HasFeature(feature))
                features.push_back(feature);
        };
        take(wgpu::FeatureName::TimestampQuery);
        if (needs.optionalFeatures)
            std::ranges::for_each(optionalFeatures, take);
        if (needs.indirectDraws)
            std::ranges::for_each(indirectFeatures, take);
        descriptor.requiredFeatureCount = features.size();
        descriptor.requiredFeatures = features.data();
        if (!needs.adapterLimits)
            return;
        adapter.GetLimits(&limits);
        descriptor.requiredLimits = &limits;
    }
};

void recordUncapturedError(WebGpuDevice& owner, const wgpu::ErrorType type, const wgpu::StringView text) {
    owner.recordError(type == wgpu::ErrorType::OutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::InvalidState, "WebGPU: " + toString(text));
}

void recordDeviceLoss(WebGpuDevice& owner, const wgpu::DeviceLostReason reason, const wgpu::StringView text) {
    if (reason == wgpu::DeviceLostReason::Destroyed || reason == wgpu::DeviceLostReason::CallbackCancelled)
        return;
    owner.recordError(ErrorCode::DeviceLost, "the WebGPU device was lost: " + toString(text));
}

#if defined(__EMSCRIPTEN__)
struct WebGpuGrant {
    DeviceNeeds needs;
    bool pagedHeap = false;
    wgpu::Instance instance;
    wgpu::Adapter adapter;
    wgpu::Device device;
    std::weak_ptr<WebGpuDevice> owner;
};

WebGpuGrant& getGrant() {
    static WebGpuGrant grant;
    return grant;
}
#endif

}

WebGpuDevice::~WebGpuDevice() {
    if (!device)
        return;
    static_cast<void>(waitIdle());
}

std::expected<void, Error> WebGpuDevice::open(const DeviceConfig& config) {
    presentation = config.presentation != nullptr;
    if (std::expected<void, Error> created = createAdapter(config.pipelineDirectory); !created)
        return created;
    if (std::expected<void, Error> created = createDevice(config); !created)
        return created;
    if (std::expected<void, Error> created = createLayouts(); !created)
        return created;
    return createEmptyResources();
}

std::expected<void, Error> WebGpuDevice::createAdapter([[maybe_unused]] const std::filesystem::path& pipelineDirectory) {
#if defined(__EMSCRIPTEN__)
    const WebGpuGrant& grant = getGrant();
    if (!grant.device)
        return fail(ErrorCode::InvalidState, "a web page opens a device only after requestDevice reports the GPU ready");
    instance = grant.instance;
    adapter = grant.adapter;
#else
    const wgpu::InstanceFeatureName timedWait = wgpu::InstanceFeatureName::TimedWaitAny;
    wgpu::InstanceDescriptor instanceDescriptor{.requiredFeatureCount = 1, .requiredFeatures = &timedWait};
    dawn::native::DawnInstanceDescriptor dawnDescriptor;
    if (!pipelineDirectory.empty()) {
        const std::filesystem::path directory = pipelineDirectory / "webgpu";
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error)
            return fail(ErrorCode::InvalidArgument, "cannot create the pipeline cache folder " + directory.string() + ": " + error.message());
        platform = std::make_unique<WebGpuPlatform>(directory);
        dawnDescriptor.platform = platform.get();
        instanceDescriptor.nextInChain = &dawnDescriptor;
    }
    //! Dawn shows experimental features such as multi-draw-indirect only with this toggle; Chrome shows them only with --enable-unsafe-webgpu.
    const char* const unsafeApis = "allow_unsafe_apis";
    wgpu::DawnTogglesDescriptor instanceToggles;
    instanceToggles.enabledToggleCount = 1;
    instanceToggles.enabledToggles = &unsafeApis;
    instanceToggles.nextInChain = instanceDescriptor.nextInChain;
    instanceDescriptor.nextInChain = &instanceToggles;
    instance = wgpu::CreateInstance(&instanceDescriptor);
    if (!instance)
        return fail(ErrorCode::Unsupported, "WebGPU is not available");
    const wgpu::RequestAdapterOptions options{.powerPreference = wgpu::PowerPreference::HighPerformance};
    std::string message;
    const wgpu::Future future =
        instance.RequestAdapter(&options, wgpu::CallbackMode::WaitAnyOnly,
                                [this, &message](const wgpu::RequestAdapterStatus status, wgpu::Adapter result, const wgpu::StringView text) {
                                    if (status == wgpu::RequestAdapterStatus::Success)
                                        adapter = std::move(result);
                                    message = toString(text);
                                });
    if (std::expected<void, Error> waited = waitFuture(future); !waited)
        return waited;
    if (!adapter)
        return fail(ErrorCode::Unsupported, "no WebGPU adapter is available: " + message);
#endif
    wgpu::AdapterInfo adapterInfo;
    adapter.GetInfo(&adapterInfo);
    info.name = toString(adapterInfo.description).empty() ? toString(adapterInfo.device) : toString(adapterInfo.description);
    info.vendorId = adapterInfo.vendorID;
    info.deviceId = adapterInfo.deviceID;
    features.minSubgroupSize = adapterInfo.subgroupMinSize;
    return {};
}

std::expected<void, Error> WebGpuDevice::createDevice(const DeviceConfig& config) {
#if defined(__EMSCRIPTEN__)
    WebGpuGrant& grant = getGrant();
    if (grant.needs != config.needs)
        return fail(ErrorCode::InvalidArgument, "the device opens with other needs than the page gave requestDevice");
    device = grant.device;
    grant.owner = weak_from_this();
#else
    WebGpuDeviceRequest request(adapter, config.needs);
    //! Like Vulkan without layers, native Dawn without validation trusts the commands, and skips the GPU checks of indirect draws and spirv-val of each shader.
    const char* const skipValidation = "skip_validation";
    const char* const spirvValidation = "enable_spirv_validation";
    wgpu::DawnTogglesDescriptor toggles;
    toggles.enabledToggleCount = 1;
    toggles.enabledToggles = &skipValidation;
    toggles.disabledToggleCount = 1;
    toggles.disabledToggles = &spirvValidation;
    if (!config.enableValidation)
        request.descriptor.nextInChain = &toggles;
    request.descriptor.SetUncapturedErrorCallback(
        [](const wgpu::Device&, const wgpu::ErrorType type, const wgpu::StringView text, WebGpuDevice* owner) { recordUncapturedError(*owner, type, text); },
        this);
    request.descriptor.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous,
        [this](const wgpu::Device&, const wgpu::DeviceLostReason reason, const wgpu::StringView text) { recordDeviceLoss(*this, reason, text); });
    std::string message;
    const wgpu::Future future =
        adapter.RequestDevice(&request.descriptor, wgpu::CallbackMode::WaitAnyOnly,
                              [this, &message](const wgpu::RequestDeviceStatus status, wgpu::Device result, const wgpu::StringView text) {
                                  if (status == wgpu::RequestDeviceStatus::Success)
                                      device = std::move(result);
                                  message = toString(text);
                              });
    if (std::expected<void, Error> waited = waitFuture(future); !waited)
        return waited;
    if (!device)
        return fail(ErrorCode::Unsupported, "the WebGPU device could not be created: " + message);
#endif
    queue = device.GetQueue();
    device.GetLimits(&limits);
    timestamps = device.HasFeature(wgpu::FeatureName::TimestampQuery);
    float32Filterable = device.HasFeature(wgpu::FeatureName::Float32Filterable);
    features.blockCompression = device.HasFeature(wgpu::FeatureName::TextureCompressionBC);
    componentSwizzle = device.HasFeature(wgpu::FeatureName::TextureComponentSwizzle);
    formatsTier1 = device.HasFeature(wgpu::FeatureName::TextureFormatsTier1);
    rg11b10Renderable = device.HasFeature(wgpu::FeatureName::RG11B10UfloatRenderable);
    depthStencil = device.HasFeature(wgpu::FeatureName::Depth32FloatStencil8);
    multiDrawIndirect = device.HasFeature(wgpu::FeatureName::MultiDrawIndirect);
    features.subgroups = device.HasFeature(wgpu::FeatureName::Subgroups);
    features.shaderFloat16 = device.HasFeature(wgpu::FeatureName::ShaderF16);
    storageImages = device.HasFeature(wgpu::FeatureName::TextureFormatsTier2) && limits.maxStorageTexturesPerShaderStage >= storagePoolBindings.count;
    PoolBindings& floatPools = sampledRanges[static_cast<std::size_t>(PoolKind::Float)];
    //! Below the 48 sampled textures of Chrome, the depth and integer images get the fewest pools that hold them, and the float pools get the rest.
    if (limits.maxSampledTexturesPerShaderStage < sampledTextureCount) {
        sampledRanges[static_cast<std::size_t>(PoolKind::Unfilterable)].count = 2;
        sampledRanges[static_cast<std::size_t>(PoolKind::Uint)].count = 1;
    }
    const std::uint32_t otherPools =
        sampledRanges[static_cast<std::size_t>(PoolKind::Unfilterable)].count + sampledRanges[static_cast<std::size_t>(PoolKind::Uint)].count;
    if (limits.maxSampledTexturesPerShaderStage <= otherPools)
        return fail(ErrorCode::Unsupported, "the WebGPU device needs more than " + std::to_string(otherPools) + " sampled textures per shader stage");
    floatPools.count = std::min(floatPools.count, limits.maxSampledTexturesPerShaderStage - otherPools);
    //! Each BC format takes a float pool, which leaves too few pools for the other formats and the targets of a device with the 16 sampled textures of the WebGPU defaults.
    features.blockCompression = features.blockCompression && floatPools.count >= 16;
    indirectDraws = config.needs.indirectDraws;
    if (indirectDraws && !device.HasFeature(wgpu::FeatureName::IndirectFirstInstance))
        return fail(ErrorCode::Unsupported, "the WebGPU device has no indirect-first-instance");
    heapLimit =
        std::min({limits.maxStorageBufferBindingSize, limits.maxBufferSize, std::uint64_t{std::numeric_limits<std::uint32_t>::max()}}) & ~std::uint64_t{3};
#if defined(__EMSCRIPTEN__)
    if (!getGrant().pagedHeap)
        return {};
    if (limits.maxStorageBuffersPerShaderStage <= otherStorageBuffers + 1)
        return fail(ErrorCode::Unsupported, "the WebGPU device fails large buffers and has too few storage buffers per stage for a paged heap");
    pageShift = pagedHeapShift;
    maxPages = std::min(maxHeapPages, limits.maxStorageBuffersPerShaderStage - otherStorageBuffers);
    heapLimit = std::uint64_t{maxPages} << pageShift;
#endif
    return {};
}

std::expected<void, Error> WebGpuDevice::createLayouts() {
    std::vector<wgpu::BindGroupLayoutEntry> plainComputeEntries{makeBufferEntry(heapBinding, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage),
                                                                makeBufferEntry(atomicBinding, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage)};
    for (std::uint32_t page = 1; page < maxPages; ++page)
        plainComputeEntries.push_back(makeBufferEntry(getPageBinding(page, true), wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage));
    for (std::uint32_t index = 0; storageImages && index < storagePoolBindings.count; ++index)
        plainComputeEntries.push_back(makeStorageEntry(storagePoolBindings.first + index, storageFormats[index]));
    std::vector<wgpu::BindGroupLayoutEntry> computeEntries = plainComputeEntries;
    appendSharedEntries(computeEntries, sampledRanges, wgpu::ShaderStage::Compute);
    std::vector<wgpu::BindGroupLayoutEntry> plainRenderEntries{makeBufferEntry(heapReadBinding, renderStages, wgpu::BufferBindingType::ReadOnlyStorage),
                                                               makeBufferEntry(atomicBinding, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Storage)};
    for (std::uint32_t page = 1; page < maxPages; ++page)
        plainRenderEntries.push_back(makeBufferEntry(getPageBinding(page, false), renderStages, wgpu::BufferBindingType::ReadOnlyStorage));
    std::vector<wgpu::BindGroupLayoutEntry> renderEntries = plainRenderEntries;
    appendSharedEntries(renderEntries, sampledRanges, renderStages);
    wgpu::BindGroupLayoutEntry argumentEntry =
        makeBufferEntry(argumentBinding, wgpu::ShaderStage::Compute | renderStages, wgpu::BufferBindingType::ReadOnlyStorage);
    argumentEntry.buffer.hasDynamicOffset = true;

    pushErrorScope();
    const wgpu::BindGroupLayoutDescriptor argumentDescriptor{.entryCount = 1, .entries = &argumentEntry};
    argumentGroupLayout = device.CreateBindGroupLayout(&argumentDescriptor);
    const wgpu::BindGroupLayoutDescriptor computeDescriptor{.entryCount = computeEntries.size(), .entries = computeEntries.data()};
    computeGroupLayout = device.CreateBindGroupLayout(&computeDescriptor);
    const std::array computeGroups{computeGroupLayout, argumentGroupLayout};
    const wgpu::PipelineLayoutDescriptor computeLayoutDescriptor{.bindGroupLayoutCount = computeGroups.size(), .bindGroupLayouts = computeGroups.data()};
    computeLayout = device.CreatePipelineLayout(&computeLayoutDescriptor);
    const wgpu::BindGroupLayoutDescriptor renderDescriptor{.entryCount = renderEntries.size(), .entries = renderEntries.data()};
    renderGroupLayout = device.CreateBindGroupLayout(&renderDescriptor);
    const std::array renderGroups{renderGroupLayout, argumentGroupLayout};
    const wgpu::PipelineLayoutDescriptor renderLayoutDescriptor{.bindGroupLayoutCount = renderGroups.size(), .bindGroupLayouts = renderGroups.data()};
    renderLayout = device.CreatePipelineLayout(&renderLayoutDescriptor);
    const wgpu::BindGroupLayoutDescriptor plainComputeDescriptor{.entryCount = plainComputeEntries.size(), .entries = plainComputeEntries.data()};
    plainComputeGroupLayout = device.CreateBindGroupLayout(&plainComputeDescriptor);
    const wgpu::BindGroupLayoutDescriptor plainRenderDescriptor{.entryCount = plainRenderEntries.size(), .entries = plainRenderEntries.data()};
    plainRenderGroupLayout = device.CreateBindGroupLayout(&plainRenderDescriptor);
    const wgpu::BindGroupLayoutDescriptor emptyDescriptor{};
    emptyGroupLayout = device.CreateBindGroupLayout(&emptyDescriptor);
    const wgpu::BindGroupDescriptor emptyGroupDescriptor{.layout = emptyGroupLayout};
    emptyGroup = device.CreateBindGroup(&emptyGroupDescriptor);

    std::array blitEntries{makeTextureEntry(0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float), makeSamplerEntry(1, wgpu::ShaderStage::Fragment),
                           makeBufferEntry(2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform)};
    blitEntries[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    const wgpu::BindGroupLayoutDescriptor blitDescriptor{.entryCount = blitEntries.size(), .entries = blitEntries.data()};
    blitGroupLayout = device.CreateBindGroupLayout(&blitDescriptor);
    const wgpu::PipelineLayoutDescriptor blitLayoutDescriptor{.bindGroupLayoutCount = 1, .bindGroupLayouts = &blitGroupLayout};
    blitLayout = device.CreatePipelineLayout(&blitLayoutDescriptor);
    blitModule = createWgslModule(device, blitSource);
    std::array mipEntries{makeTextureEntry(0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::UnfilterableFloat),
                          makeBufferEntry(1, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform)};
    mipEntries[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    const wgpu::BindGroupLayoutDescriptor mipDescriptor{.entryCount = mipEntries.size(), .entries = mipEntries.data()};
    mipGroupLayout = device.CreateBindGroupLayout(&mipDescriptor);
    const wgpu::PipelineLayoutDescriptor mipLayoutDescriptor{.bindGroupLayoutCount = 1, .bindGroupLayouts = &mipGroupLayout};
    mipLayout = device.CreatePipelineLayout(&mipLayoutDescriptor);
    mipModule = createWgslModule(device, mipSource);
    std::expected<std::string, Error> patchText = pageHeap(std::string(patchSource), std::array{heapBinding});
    if (!patchText)
        return std::unexpected(std::move(patchText.error()));
    wgpu::ComputePipelineDescriptor patchDescriptor{.layout = computeLayout};
    patchDescriptor.compute.module = createWgslModule(device, *patchText);
    patchDescriptor.compute.entryPoint = "main";
    patchPipeline = device.CreateComputePipeline(&patchDescriptor);
    std::vector countEntries{makeBufferEntry(0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage),
                             makeBufferEntry(1, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage),
                             makeBufferEntry(2, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage)};
    for (std::uint32_t page = 1; page < maxPages; ++page)
        countEntries.push_back(makeBufferEntry(getPageBinding(page, false), wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage));
    std::expected<std::string, Error> countText = pageHeap(std::string(countSource), std::array{std::uint32_t{0}});
    if (!countText)
        return std::unexpected(std::move(countText.error()));
    const wgpu::BindGroupLayoutDescriptor countDescriptor{.entryCount = countEntries.size(), .entries = countEntries.data()};
    countGroupLayout = device.CreateBindGroupLayout(&countDescriptor);
    const std::array countGroups{countGroupLayout, argumentGroupLayout};
    const wgpu::PipelineLayoutDescriptor countLayoutDescriptor{.bindGroupLayoutCount = countGroups.size(), .bindGroupLayouts = countGroups.data()};
    wgpu::ComputePipelineDescriptor countPipelineDescriptor{.layout = device.CreatePipelineLayout(&countLayoutDescriptor)};
    countPipelineDescriptor.compute.module = createWgslModule(device, *countText);
    countPipelineDescriptor.compute.entryPoint = "main";
    countPipeline = device.CreateComputePipeline(&countPipelineDescriptor);
    const wgpu::SamplerDescriptor samplerDescriptor{.magFilter = wgpu::FilterMode::Linear, .minFilter = wgpu::FilterMode::Linear};
    blitSampler = device.CreateSampler(&samplerDescriptor);
    return popErrorScope("the WebGPU bind group layouts");
}

std::expected<void, Error> WebGpuDevice::createEmptyResources() {
    pushErrorScope();
    const wgpu::TextureViewDescriptor arrayView{.dimension = wgpu::TextureViewDimension::e2DArray};
    for (std::size_t kind = 0; kind < emptySampled.size(); ++kind) {
        const wgpu::TextureDescriptor descriptor{.usage = wgpu::TextureUsage::TextureBinding, .size = {1, 1, 1}, .format = emptySampledFormats[kind]};
        emptySampled[kind] = device.CreateTexture(&descriptor).CreateView(&arrayView);
    }
    for (std::size_t index = 0; storageImages && index < emptyStorage.size(); ++index) {
        const wgpu::TextureDescriptor descriptor{.usage = wgpu::TextureUsage::StorageBinding, .size = {1, 1, 1}, .format = storageFormats[index]};
        emptyStorage[index] = device.CreateTexture(&descriptor).CreateView(&arrayView);
    }
    const wgpu::SamplerDescriptor samplerDescriptor{.magFilter = wgpu::FilterMode::Linear,
                                                    .minFilter = wgpu::FilterMode::Linear,
                                                    .mipmapFilter = wgpu::MipmapFilterMode::Linear,
                                                    .maxAnisotropy = 16};
    sampler = device.CreateSampler(&samplerDescriptor);
    reserve(argumentBuffer, argumentBufferBytes, argumentUsage);
    for (std::size_t index = 0; index < storagePools.size(); ++index)
        storagePools[index].format = storageFormats[index];

    for (std::size_t memory = 0; memory < heaps.size(); ++memory) {
        const std::uint64_t heapBytes = memory == 0 && isPaged() ? getPageBytes() : std::min(initialHeapBytes[memory], heapLimit);
        const wgpu::BufferDescriptor heapDescriptor{.label = heapLabels[memory], .usage = heapUsage, .size = heapBytes};
        heaps[memory].pages = {device.CreateBuffer(&heapDescriptor)};
        heaps[memory].ranges = RangeAllocator(heapBytes);
    }
    for (std::uint32_t page = 1; page < maxPages; ++page) {
        const wgpu::BufferDescriptor descriptor{.usage = wgpu::BufferUsage::Storage, .size = 256};
        missingPages.push_back(device.CreateBuffer(&descriptor));
    }
    if (isPaged()) {
        const wgpu::BufferDescriptor descriptor{.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
                                                .size = alignUp(std::uint64_t{limits.maxTextureDimension2D} * 16, 256)};
        rowScratch = device.CreateBuffer(&descriptor);
    }
    if (std::expected<void, Error> created = popErrorScope("the WebGPU heap"); !created)
        return created;
    if (!heaps[0].ranges.allocate(heapReservedBytes, 1))
        return fail(ErrorCode::OutOfMemory, "the WebGPU heap has no room for its reserved range");
    return {};
}

void WebGpuDevice::reserve(wgpu::Buffer& buffer, const std::uint64_t size, const wgpu::BufferUsage usage) {
    //! The buffer is at most four times the size it needs, so one large upload does not hold its memory for the rest of the session.
    const std::uint64_t wanted = std::bit_ceil(std::max<std::uint64_t>(alignUp(size, 256), 64ull << 10));
    if (!buffer && size == 0)
        return;
    if (buffer && buffer.GetSize() >= size && buffer.GetSize() <= wanted * 4)
        return;
    if (buffer)
        buffer.Destroy();
    const wgpu::BufferDescriptor descriptor{.usage = usage, .size = wanted};
    buffer = device.CreateBuffer(&descriptor);
}

std::expected<void, Error> WebGpuDevice::growHeap(const BufferMemory memory, const std::uint64_t required) {
    if (required > heapLimit)
        return fail(ErrorCode::OutOfMemory, "the WebGPU heap is full; this device holds " + std::to_string(heapLimit) + " bytes in it");
    if (memory == BufferMemory::Plain && isPaged())
        return resizePages(alignUp(required, getPageBytes()) >> pageShift);
    //! The copy keeps the old and the new heap alive together, so the heap grows by a quarter more than it needs, not to double its size.
    return resizeHeap(memory, std::min(alignUp(required + required / 4, 256), heapLimit));
}

std::expected<void, Error> WebGpuDevice::resizeHeap(const BufferMemory memory, const std::uint64_t target) {
    GpuHeap& heap = heaps[static_cast<std::size_t>(memory)];
    pushErrorScope();
    const wgpu::BufferDescriptor descriptor{.label = heapLabels[static_cast<std::size_t>(memory)], .usage = heapUsage, .size = target};
    wgpu::Buffer grown = device.CreateBuffer(&descriptor);
    const wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(heap.pages[0], 0, grown, 0, std::min(heap.ranges.getSize(), target));
    const wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);
    if (std::expected<void, Error> grew = popErrorScope("the WebGPU heap"); !grew)
        return grew;
    //! The browser frees a released buffer only at garbage collection. Lists bind the heap when they are submitted, so the old one serves only submitted work.
    heap.pages[0].Destroy();
    heap.pages[0] = std::move(grown);
    if (target > heap.ranges.getSize())
        heap.ranges.grow(target);
    else
        heap.ranges.shrink(target);
    ++version;
    return {};
}

std::expected<void, Error> WebGpuDevice::resizePages(const std::size_t count) {
    GpuHeap& heap = heaps[0];
    pushErrorScope();
    for (std::size_t page = heap.pages.size(); page < count; ++page) {
        const wgpu::BufferDescriptor descriptor{.label = heapLabels[0], .usage = heapUsage, .size = getPageBytes()};
        heap.pages.push_back(device.CreateBuffer(&descriptor));
    }
    if (std::expected<void, Error> grew = popErrorScope("the WebGPU heap"); !grew)
        return grew;
    for (std::size_t page = count; page < heap.pages.size(); ++page)
        heap.pages[page].Destroy();
    heap.pages.resize(count);
    const std::uint64_t size = std::uint64_t{count} << pageShift;
    if (size > heap.ranges.getSize())
        heap.ranges.grow(size);
    else
        heap.ranges.shrink(size);
    ++version;
    return {};
}

std::expected<std::uint64_t, Error> WebGpuDevice::allocate(const BufferMemory memory, const std::uint64_t size, const std::uint64_t alignment) {
    std::lock_guard lock(mutex);
    RangeAllocator& ranges = heaps[static_cast<std::size_t>(memory)].ranges;
    const std::uint64_t base = std::uint64_t{static_cast<std::uint8_t>(memory)} << 32;
    const std::uint64_t page = memory == BufferMemory::Plain && isPaged() ? getPageBytes() : 0;
    if (std::optional<std::uint64_t> offset = ranges.allocate(size, alignment, page))
        return base | *offset;
    if (std::expected<void, Error> grown = growHeap(memory, ranges.getSize() + size + alignment); !grown)
        return std::unexpected(std::move(grown.error()));
    if (std::optional<std::uint64_t> offset = ranges.allocate(size, alignment, page))
        return base | *offset;
    return fail(ErrorCode::OutOfMemory, "the WebGPU heap has no free range for the allocation");
}

void WebGpuDevice::release(const std::uint64_t address, const std::uint64_t size) {
    retire([this, address, size] {
        heaps[address >> 32].ranges.release(address & addressOffsetMask, size);
        trimPending = true;
    });
}

std::expected<void, Error> WebGpuDevice::trim() {
    if (!std::exchange(trimPending, false))
        return {};
    if (isPaged()) {
        const std::uint64_t used = heaps[0].ranges.getUsedEnd();
        const std::size_t pages = std::max<std::size_t>(alignUp(used + used / 4, getPageBytes()) >> pageShift, 1);
        if (pages < heaps[0].pages.size())
            if (std::expected<void, Error> shrunk = resizePages(pages); !shrunk)
                return shrunk;
    }
    for (std::size_t memory = isPaged() ? 1 : 0; memory < heaps.size(); ++memory) {
        const std::uint64_t used = heaps[memory].ranges.getUsedEnd();
        if (used * 2 > heaps[memory].ranges.getSize())
            continue;
        const std::uint64_t target = std::max(alignUp(used + used / 4, 256), std::min(initialHeapBytes[memory], heapLimit));
        if (target < heaps[memory].ranges.getSize())
            if (std::expected<void, Error> shrunk = resizeHeap(static_cast<BufferMemory>(memory), target); !shrunk)
                return shrunk;
    }
    for (SampledPool& pool : sampledPools)
        if (pool.texture)
            if (std::expected<void, Error> trimmed = trimSampledPool(pool); !trimmed)
                return trimmed;
    for (StoragePool& pool : storagePools)
        if (std::expected<void, Error> trimmed = trimStoragePool(pool); !trimmed)
            return trimmed;
    return {};
}

void WebGpuDevice::retire(std::function<void()> release) {
    std::lock_guard lock(mutex);
    retired.emplace_back(nextListId - 1, std::move(release));
    releaseRetired();
}

std::uint64_t WebGpuDevice::openList(WebGpuCommandList& list) {
    std::lock_guard lock(mutex);
    list.commands.swap(spareCommands);
    list.arguments.swap(spareArguments);
    list.uploads.swap(spareUploads);
    openLists.insert(nextListId);
    return nextListId++;
}

void WebGpuDevice::closeList(WebGpuCommandList& list) {
    //! The commands release their resources outside the lock, because a release retires through it.
    list.commands.clear();
    list.arguments.clear();
    list.uploads.clear();
    std::lock_guard lock(mutex);
    if (list.commands.capacity() > spareCommands.capacity())
        list.commands.swap(spareCommands);
    if (list.arguments.capacity() > spareArguments.capacity())
        list.arguments.swap(spareArguments);
    if (list.uploads.capacity() > spareUploads.capacity())
        list.uploads.swap(spareUploads);
    if (openLists.erase(list.id))
        releaseRetired();
}

void WebGpuDevice::releaseRetired() {
    const std::uint64_t lowestOpen = openLists.empty() ? std::numeric_limits<std::uint64_t>::max() : *openLists.begin();
    while (!retired.empty() && retired.front().first < lowestOpen) {
        const std::function<void()> release = std::move(retired.front().second);
        retired.pop_front();
        release();
    }
}

void WebGpuDevice::updateBindGroups() {
    if (groupVersion == version)
        return;
    std::vector<wgpu::BindGroupEntry> shared;
    for (std::size_t kind = 0; kind < sampledRanges.size(); ++kind)
        for (std::uint32_t index = 0; index < sampledRanges[kind].count; ++index) {
            const std::uint32_t binding = sampledRanges[kind].first + index;
            const wgpu::TextureView& view = sampledPools[binding].view ? sampledPools[binding].view : emptySampled[getPoolKind(binding)];
            shared.push_back({.binding = binding, .textureView = view});
        }
    shared.push_back({.binding = samplerBinding, .sampler = sampler});

    const auto pageOf = [&](const std::uint32_t page) -> const wgpu::Buffer& {
        return page < heaps[0].pages.size() ? heaps[0].pages[page] : missingPages[page - 1];
    };
    std::vector<wgpu::BindGroupEntry> plainComputeEntries{{.binding = heapBinding, .buffer = heaps[0].pages[0]},
                                                          {.binding = atomicBinding, .buffer = heaps[1].pages[0]}};
    for (std::uint32_t page = 1; page < maxPages; ++page)
        plainComputeEntries.push_back({.binding = getPageBinding(page, true), .buffer = pageOf(page)});
    for (std::uint32_t index = 0; storageImages && index < storagePoolBindings.count; ++index)
        plainComputeEntries.push_back(
            {.binding = storagePoolBindings.first + index, .textureView = storagePools[index].view ? storagePools[index].view : emptyStorage[index]});
    std::vector<wgpu::BindGroupEntry> computeEntries = plainComputeEntries;
    computeEntries.insert(computeEntries.end(), shared.begin(), shared.end());
    std::vector<wgpu::BindGroupEntry> plainRenderEntries{{.binding = heapReadBinding, .buffer = heaps[0].pages[0]},
                                                         {.binding = atomicBinding, .buffer = heaps[1].pages[0]}};
    for (std::uint32_t page = 1; page < maxPages; ++page)
        plainRenderEntries.push_back({.binding = getPageBinding(page, false), .buffer = pageOf(page)});
    std::vector<wgpu::BindGroupEntry> renderEntries = plainRenderEntries;
    renderEntries.insert(renderEntries.end(), shared.begin(), shared.end());

    const wgpu::BindGroupDescriptor computeDescriptor{.layout = computeGroupLayout, .entryCount = computeEntries.size(), .entries = computeEntries.data()};
    computeGroup = device.CreateBindGroup(&computeDescriptor);
    const wgpu::BindGroupDescriptor renderDescriptor{.layout = renderGroupLayout, .entryCount = renderEntries.size(), .entries = renderEntries.data()};
    renderGroup = device.CreateBindGroup(&renderDescriptor);
    const wgpu::BindGroupDescriptor plainComputeDescriptor{
        .layout = plainComputeGroupLayout, .entryCount = plainComputeEntries.size(), .entries = plainComputeEntries.data()};
    plainComputeGroup = device.CreateBindGroup(&plainComputeDescriptor);
    const wgpu::BindGroupDescriptor plainRenderDescriptor{
        .layout = plainRenderGroupLayout, .entryCount = plainRenderEntries.size(), .entries = plainRenderEntries.data()};
    plainRenderGroup = device.CreateBindGroup(&plainRenderDescriptor);
    const wgpu::BindGroupEntry argumentEntry{.binding = argumentBinding, .buffer = argumentBuffer, .size = argumentWindowBytes};
    const wgpu::BindGroupDescriptor argumentDescriptor{.layout = argumentGroupLayout, .entryCount = 1, .entries = &argumentEntry};
    argumentGroup = device.CreateBindGroup(&argumentDescriptor);
    groupVersion = version;
}

void WebGpuDevice::forEachPage(const std::uint64_t address, const std::uint64_t size,
                               const std::function<void(const wgpu::Buffer&, std::uint64_t, std::uint64_t, std::uint64_t)>& visit) const {
    for (std::uint64_t part = 0; part < size;) {
        const std::uint64_t offset = getBufferOffset(address + part);
        const std::uint64_t bytes = std::min(size - part, (address >> 32) != 0 ? size : getPageBytes() - offset);
        visit(getBuffer(address + part), offset, part, bytes);
        part += bytes;
    }
}

std::uint32_t WebGpuDevice::getPageBinding(const std::uint32_t page, const bool writable) const {
    if (page == 0)
        return writable ? heapBinding : heapReadBinding;
    return bindingCount + page - 1 + (writable ? 0 : maxPages - 1);
}

namespace {

bool isWordCharacter(const char character) {
    return std::isalnum(static_cast<unsigned char>(character)) || character == '_';
}

std::size_t skipSpaces(const std::string_view text, std::size_t position) {
    while (position < text.size() && std::isspace(static_cast<unsigned char>(text[position])))
        ++position;
    return position;
}

std::size_t findClosingBracket(const std::string_view text, const std::size_t open) {
    std::size_t depth = 0;
    for (std::size_t position = open; position < text.size(); ++position) {
        depth += text[position] == '[' ? 1 : 0;
        if (text[position] == ']' && --depth == 0)
            return position;
    }
    return std::string_view::npos;
}

std::string writePageSwitch(const std::string_view name, const std::uint32_t pages, const std::uint32_t wordShift, const std::string_view pageName,
                            const bool store) {
    std::string code = store ? std::format("fn {}_set(word : u32, value : u32) {{\n", name) : std::format("fn {}_word(word : u32) -> u32 {{\n", name);
    code += std::format("    let offset = word & {}u;\n    switch (word >> {}u) {{\n", (1u << wordShift) - 1, wordShift);
    for (std::uint32_t page = 1; page < pages; ++page)
        code += store ? std::format("    case {}u: {{ {}_{}[offset] = value; }}\n", page, pageName, page)
                      : std::format("    case {}u: {{ return {}_{}[offset]; }}\n", page, pageName, page);
    code += store ? std::format("    default: {{ {}[offset] = value; }}\n", name) : std::format("    default: {{ return {}[offset]; }}\n", name);
    return code + "    }\n}\n";
}

}

std::expected<std::string, Error> WebGpuDevice::pageHeap(std::string text, const std::span<const std::uint32_t> bindings) const {
    if (!isPaged())
        return text;
    for (const std::uint32_t binding : bindings) {
        const std::string prefix = std::format("@binding({}) @group(0) var<storage, ", binding);
        const std::size_t declaration = text.find(prefix);
        if (declaration == std::string::npos)
            continue;
        const std::size_t nameStart = skipSpaces(text, text.find('>', declaration) + 1);
        std::size_t nameEnd = nameStart;
        while (nameEnd < text.size() && isWordCharacter(text[nameEnd]))
            ++nameEnd;
        const std::string name = text.substr(nameStart, nameEnd - nameStart);
        const bool writable = text.compare(declaration + prefix.size(), 10, "read_write") == 0;
        if (!text.substr(nameEnd, text.find('\n', nameEnd) - nameEnd).contains("array<u32>"))
            return fail(ErrorCode::InvalidShader, "the paged WebGPU heap needs the heap variable " + name + " as array<u32>");
        bool used = false;
        for (std::size_t position = text.find(name); position != std::string::npos; position = text.find(name, position)) {
            const std::size_t after = position + name.size();
            if ((position > 0 && isWordCharacter(text[position - 1])) || (after < text.size() && isWordCharacter(text[after]))) {
                position = after;
                continue;
            }
            if (const std::size_t next = skipSpaces(text, after); next < text.size() && text[next] == ':') {
                position = after;
                continue;
            }
            if (after >= text.size() || text[after] != '[')
                return fail(ErrorCode::InvalidShader, "the paged WebGPU heap can only index the heap variable " + name);
            const std::size_t close = findClosingBracket(text, after);
            if (close == std::string::npos)
                return fail(ErrorCode::InvalidShader, "an index of the heap variable " + name + " has no closing bracket");
            const std::string index = text.substr(after + 1, close - after - 1);
            const std::size_t next = skipSpaces(text, close + 1);
            const bool assigned = next < text.size() && text[next] == '=' && (next + 1 >= text.size() || text[next + 1] != '=');
            if (!assigned && next + 1 < text.size() && text[next + 1] == '=' && std::string_view("+-*/%&|^").contains(text[next]))
                return fail(ErrorCode::InvalidShader, "the paged WebGPU heap cannot rewrite a compound assignment to " + name);
            if (assigned) {
                const std::size_t end = text.find(';', next);
                const std::string value = text.substr(next + 1, end - next - 1);
                text.replace(position, end - position, std::format("{}_set(u32({}), {})", name, index, value));
            } else {
                text.replace(position, close + 1 - position, std::format("{}_word(u32({}))", name, index));
            }
            used = true;
        }
        if (!used)
            continue;
        const std::string pageName = name + "_page";
        std::string accessors;
        for (std::uint32_t page = 1; page < maxPages; ++page)
            accessors += std::format("@binding({}) @group(0) var<storage, {}> {}_{} : array<u32>;\n", getPageBinding(page, writable),
                                     writable ? "read_write" : "read", pageName, page);
        accessors += writePageSwitch(name, maxPages, pageShift - 2, pageName, false);
        if (writable)
            accessors += writePageSwitch(name, maxPages, pageShift - 2, pageName, true);
        text += "\n" + accessors;
    }
    return text;
}

std::expected<std::shared_ptr<const WebGpuBindLayout>, Error> WebGpuDevice::getBindLayout(const std::span<const BindingKind> kinds) {
    std::vector<BindingKind> key(kinds.begin(), kinds.end());
    std::lock_guard lock(mutex);
    if (const auto found = bindLayouts.find(key); found != bindLayouts.end())
        return found->second;
    constexpr wgpu::ShaderStage stages = wgpu::ShaderStage::Compute | renderStages;
    std::vector<wgpu::BindGroupLayoutEntry> entries;
    for (std::uint32_t binding = 0; binding < kinds.size(); ++binding) {
        if (kinds[binding] == BindingKind::Sampler) {
            entries.push_back(makeSamplerEntry(binding, stages));
            continue;
        }
        const wgpu::TextureSampleType type = kinds[binding] == BindingKind::Texture       ? wgpu::TextureSampleType::Float
                                             : kinds[binding] == BindingKind::UintTexture ? wgpu::TextureSampleType::Uint
                                                                                          : wgpu::TextureSampleType::UnfilterableFloat;
        wgpu::BindGroupLayoutEntry entry = makeTextureEntry(binding, stages, type);
        entry.texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries.push_back(entry);
    }
    auto layout = std::make_shared<WebGpuBindLayout>();
    layout->kinds = std::move(key);
    const wgpu::BindGroupLayoutDescriptor descriptor{.entryCount = entries.size(), .entries = entries.data()};
    pushErrorScope();
    layout->layout = device.CreateBindGroupLayout(&descriptor);
    if (std::expected<void, Error> created = popErrorScope("creating a WebGPU bind group layout"); !created)
        return std::unexpected(std::move(created.error()));
    return bindLayouts.emplace(layout->kinds, std::move(layout)).first->second;
}

std::expected<BindLayouts, Error> WebGpuDevice::getBindLayouts(const std::array<std::span<const BindingKind>, maxBindGroups>& kinds) {
    BindLayouts layouts;
    for (std::size_t index = 0; index < kinds.size(); ++index) {
        if (kinds[index].empty())
            continue;
        std::expected<std::shared_ptr<const WebGpuBindLayout>, Error> layout = getBindLayout(kinds[index]);
        if (!layout)
            return std::unexpected(std::move(layout.error()));
        layouts[index] = std::move(*layout);
    }
    return layouts;
}

std::expected<wgpu::PipelineLayout, Error> WebGpuDevice::createPipelineLayout(const bool compute, const GroupLayout& layout) {
    std::lock_guard lock(mutex);
    const bool user = std::ranges::any_of(layout.groups, [](const std::shared_ptr<const BindLayout>& group) { return group != nullptr; });
    if (!user && layout.pools)
        return compute ? computeLayout : renderLayout;
    std::uint32_t textures = 0;
    std::uint32_t samplers = 0;
    for (const std::shared_ptr<const BindLayout>& group : layout.groups)
        for (const BindingKind kind : group ? group->kinds : std::vector<BindingKind>{})
            ++(kind == BindingKind::Sampler ? samplers : textures);
    for (const PoolBindings& range : sampledRanges)
        textures += layout.pools ? range.count : 0;
    samplers += layout.pools ? 1 : 0;
    if (textures > limits.maxSampledTexturesPerShaderStage || samplers > limits.maxSamplersPerShaderStage)
        return fail(ErrorCode::Unsupported, std::format("the shaders sample {} textures with {} samplers through handles and bind groups, and a stage of this "
                                                        "WebGPU device has {} textures and {} samplers",
                                                        textures, samplers, limits.maxSampledTexturesPerShaderStage, limits.maxSamplersPerShaderStage));
    const wgpu::BindGroupLayout& pools = compute ? computeGroupLayout : renderGroupLayout;
    const wgpu::BindGroupLayout& plain = compute ? plainComputeGroupLayout : plainRenderGroupLayout;
    std::vector<wgpu::BindGroupLayout> groups{layout.pools ? pools : plain, argumentGroupLayout};
    for (std::size_t index = 0; user && index < layout.groups.size(); ++index)
        groups.push_back(layout.groups[index] ? static_cast<const WebGpuBindLayout&>(*layout.groups[index]).layout : emptyGroupLayout);
    while (groups.size() > 2 && groups.back().Get() == emptyGroupLayout.Get())
        groups.pop_back();
    const wgpu::PipelineLayoutDescriptor descriptor{.bindGroupLayoutCount = groups.size(), .bindGroupLayouts = groups.data()};
    pushErrorScope();
    wgpu::PipelineLayout created = device.CreatePipelineLayout(&descriptor);
    if (std::expected<void, Error> checked = popErrorScope("creating a WebGPU pipeline layout"); !checked)
        return std::unexpected(std::move(checked.error()));
    return created;
}

std::expected<wgpu::RenderPipeline, Error> WebGpuDevice::getBlitPipeline(const wgpu::TextureFormat format) {
    if (const auto found = blitPipelines.find(format); found != blitPipelines.end())
        return found->second;
    const wgpu::ColorTargetState target{.format = format};
    const wgpu::FragmentState fragment{.module = blitModule, .entryPoint = "fragmentMain", .targetCount = 1, .targets = &target};
    wgpu::RenderPipelineDescriptor descriptor{.layout = blitLayout, .fragment = &fragment};
    descriptor.vertex.module = blitModule;
    descriptor.vertex.entryPoint = "vertexMain";
    pushErrorScope();
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&descriptor);
    if (std::expected<void, Error> created = popErrorScope("the blit pipeline"); !created)
        return std::unexpected(std::move(created.error()));
    blitPipelines.emplace(format, pipeline);
    return pipeline;
}

std::expected<wgpu::RenderPipeline, Error> WebGpuDevice::getMipPipeline(const wgpu::TextureFormat format) {
    if (const auto found = mipPipelines.find(format); found != mipPipelines.end())
        return found->second;
    const wgpu::ColorTargetState target{.format = format};
    const wgpu::FragmentState fragment{.module = mipModule, .entryPoint = "fragmentMain", .targetCount = 1, .targets = &target};
    wgpu::RenderPipelineDescriptor descriptor{.layout = mipLayout, .fragment = &fragment};
    descriptor.vertex.module = mipModule;
    descriptor.vertex.entryPoint = "vertexMain";
    pushErrorScope();
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&descriptor);
    if (std::expected<void, Error> created = popErrorScope("the mip pipeline"); !created)
        return std::unexpected(std::move(created.error()));
    mipPipelines.emplace(format, pipeline);
    return pipeline;
}

void WebGpuDevice::recordError(const ErrorCode code, const std::string& message) {
    std::lock_guard lock(errorMutex);
    if (!deviceError)
        deviceError = Error{code, message};
}

std::expected<void, Error> WebGpuDevice::takeError() {
    std::lock_guard lock(errorMutex);
    if (!deviceError)
        return {};
    Error error = std::move(*deviceError);
    deviceError.reset();
    return std::unexpected(std::move(error));
}

void WebGpuDevice::pushErrorScope() {
    device.PushErrorScope(wgpu::ErrorFilter::Validation);
    device.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
}

std::expected<void, Error> WebGpuDevice::popErrorScope(const std::string_view operation) {
#if defined(__EMSCRIPTEN__)
    //! Waiting on an error scope yields to the browser and expires the canvas texture of the frame, so the errors reach the next takeError.
    for (const ErrorCode code : {ErrorCode::OutOfMemory, ErrorCode::InvalidArgument})
        device.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous,
                             [owner = weak_from_this(), code, label = std::string(operation)](const wgpu::PopErrorScopeStatus, const wgpu::ErrorType type,
                                                                                              const wgpu::StringView text) {
                                 if (type == wgpu::ErrorType::NoError)
                                     return;
                                 if (const std::shared_ptr<WebGpuDevice> locked = owner.lock())
                                     locked->recordError(code, label + " failed: " + toString(text));
                             });
    return {};
#else
    std::optional<Error> error;
    for (const ErrorCode code : {ErrorCode::OutOfMemory, ErrorCode::InvalidArgument}) {
        const wgpu::Future future =
            device.PopErrorScope(wgpu::CallbackMode::WaitAnyOnly,
                                 [&error, code, operation](const wgpu::PopErrorScopeStatus, const wgpu::ErrorType type, const wgpu::StringView text) {
                                     if (type != wgpu::ErrorType::NoError && !error)
                                         error = Error{code, std::string(operation) + " failed: " + toString(text)};
                                 });
        if (std::expected<void, Error> waited = waitFuture(future); !waited)
            return waited;
    }
    if (error)
        return std::unexpected(std::move(*error));
    return {};
#endif
}

std::expected<void, Error> WebGpuDevice::waitFuture(const wgpu::Future future) {
    const wgpu::WaitStatus status = instance.WaitAny(future, std::numeric_limits<std::uint64_t>::max());
    if (status != wgpu::WaitStatus::Success)
        return fail(ErrorCode::InvalidState, "waiting on a WebGPU future failed");
    return {};
}

std::expected<Token, Error> WebGpuDevice::submitCommands(const wgpu::CommandBuffer& commands) {
    queue.Submit(1, &commands);
    const std::uint64_t value = ++submitted;
    const wgpu::Future future =
        queue.OnSubmittedWorkDone(wgpu::CallbackMode::AllowProcessEvents, [this, value](const wgpu::QueueWorkDoneStatus, const wgpu::StringView) {
            std::uint64_t done = completed.load();
            while (done < value && !completed.compare_exchange_weak(done, value)) {
            }
        });
    pending.emplace_back(value, future);
    return Token{value, Queue::Graphics};
}

void WebGpuDevice::lendSurface(WebGpuImage& image) {
    if (!image.surface || image.texture)
        return;
    wgpu::SurfaceTexture current;
    image.surface.GetCurrentTexture(&current);
    const bool success = current.status == wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal ||
                         current.status == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal;
    image.surfaceShown = success && current.texture.GetWidth() == image.width && current.texture.GetHeight() == image.height;
    image.surfaceSuboptimal = current.status == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal;
    if (image.surfaceShown) {
        image.texture = current.texture;
        return;
    }
    //! The surface gives no texture of the frame's size, so the frame draws into a texture of its own and present drops it.
    const wgpu::TextureDescriptor descriptor{.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst,
                                             .size = {image.width, image.height, 1},
                                             .format = image.nativeFormat};
    image.texture = device.CreateTexture(&descriptor);
    image.ownsTexture = true;
}

void WebGpuDevice::reap() {
    while (!pending.empty() && pending.front().first <= completed.load())
        pending.pop_front();
}

std::expected<Token, Error> WebGpuDevice::submit(CommandList& list, const std::span<const Token>) {
    auto& webList = static_cast<WebGpuCommandList&>(list);
    if (webList.device.get() != this)
        return fail(ErrorCode::InvalidArgument, "the command list belongs to another device");
    if (webList.closed)
        return fail(ErrorCode::InvalidState, "the command list was already submitted");
    webList.closed = true;
    if (webList.error)
        return std::unexpected(*webList.error);
    if (webList.rendering)
        return fail(ErrorCode::InvalidState, "the command list ends inside beginRender");
    if (webList.concurrent)
        return fail(ErrorCode::InvalidState, "the command list ends inside beginConcurrent");

    std::lock_guard lock(mutex);
    if (!webList.arguments.empty()) {
        const wgpu::Buffer previous = argumentBuffer;
        reserve(argumentBuffer, webList.arguments.size() + argumentWindowBytes, argumentUsage);
        version += argumentBuffer.Get() != previous.Get();
        queue.WriteBuffer(argumentBuffer, 0, webList.arguments.data(), webList.arguments.size());
    }
    reserve(staging, webList.uploads.size(), wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst);
    if (!webList.uploads.empty())
        queue.WriteBuffer(staging, 0, webList.uploads.data(), webList.uploads.size());
    reserve(indirect, std::uint64_t{webList.indirectDispatches} * indirectSlotBytes, wgpu::BufferUsage::Indirect | wgpu::BufferUsage::CopyDst);
    reserve(drawScratch, webList.drawScratchBytes, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect);
    for (const std::shared_ptr<WebGpuReadback>& readback : webList.readbacks)
        readback->buffer.Unmap();

    const wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    std::vector<std::shared_ptr<WebGpuTimestampQuery>> ended;
    std::expected<void, Error> replayed = replay(webList, encoder, ended);
    if (!replayed)
        return std::unexpected(std::move(replayed.error()));
    std::expected<Token, Error> token = submitCommands(encoder.Finish());
    closeList(webList);
    for (const std::shared_ptr<WebGpuReadback>& readback : webList.readbacks) {
        if (!readback->recorded)
            continue;
        readback->recorded = false;
        readback->map = std::make_shared<MapState>();
        readback->future = readback->buffer.MapAsync(wgpu::MapMode::Read, 0, readback->buffer.GetSize(), wgpu::CallbackMode::AllowProcessEvents,
                                                     [map = readback->map](const wgpu::MapAsyncStatus status, const wgpu::StringView text) {
                                                         map->status = status;
                                                         map->message = toString(text);
                                                         map->finished = true;
                                                     });
    }
    for (const std::shared_ptr<WebGpuTimestampQuery>& query : ended) {
        query->mapping = true;
        query->readback.MapAsync(wgpu::MapMode::Read, 0, 16, wgpu::CallbackMode::AllowProcessEvents,
                                 [query](const wgpu::MapAsyncStatus status, const wgpu::StringView) {
                                     if (status == wgpu::MapAsyncStatus::Success) {
                                         std::array<std::uint64_t, 2> values{};
                                         std::memcpy(values.data(), query->readback.GetConstMappedRange(0, 16), sizeof(values));
                                         query->readback.Unmap();
                                         query->milliseconds = static_cast<double>(values[1] - values[0]) * 1.0e-6;
                                     }
                                     query->mapping = false;
                                 });
    }
    instance.ProcessEvents();
    reap();
    {
        std::lock_guard lock(mutex);
        if (std::expected<void, Error> trimmed = trim(); !trimmed)
            return std::unexpected(std::move(trimmed.error()));
    }
    if (std::expected<void, Error> checked = takeError(); !checked)
        return std::unexpected(std::move(checked.error()));
    return Token{token->value, list.queue};
}

std::expected<void, Error> WebGpuDevice::download(const std::uint64_t size, const std::function<void(const wgpu::CommandEncoder&, const wgpu::Buffer&)>& record,
                                                  const std::function<void(std::span<const std::byte>)>& read) {
    wgpu::Buffer readback;
    {
        std::lock_guard lock(mutex);
        const wgpu::BufferDescriptor descriptor{.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, .size = alignUp(size, 4)};
        readback = device.CreateBuffer(&descriptor);
        const wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        record(encoder, readback);
        static_cast<void>(submitCommands(encoder.Finish()));
    }
    wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
    std::string message;
    const wgpu::Future future = readback.MapAsync(wgpu::MapMode::Read, 0, alignUp(size, 4), wgpu::CallbackMode::WaitAnyOnly,
                                                  [&status, &message](const wgpu::MapAsyncStatus result, const wgpu::StringView text) {
                                                      status = result;
                                                      message = toString(text);
                                                  });
    if (std::expected<void, Error> waited = waitFuture(future); !waited)
        return waited;
    if (std::expected<void, Error> checked = takeError(); !checked)
        return checked;
    if (status != wgpu::MapAsyncStatus::Success)
        return fail(ErrorCode::DeviceLost, "mapping the WebGPU readback buffer failed: " + message);
    read(std::span(static_cast<const std::byte*>(readback.GetConstMappedRange(0, alignUp(size, 4))), size));
    readback.Unmap();
    return {};
}

std::expected<void, Error> WebGpuDevice::wait(const Token token) {
    if (!token || isFinished(token))
        return takeError();
#if defined(__EMSCRIPTEN__)
    return fail(ErrorCode::Unsupported, "a web page cannot wait for the GPU; it asks isFinished in a later frame");
#else
    wgpu::Future future;
    {
        std::lock_guard lock(mutex);
        const auto found = std::ranges::find_if(pending, [&token](const auto& entry) { return entry.first >= token.value; });
        if (found == pending.end())
            return fail(ErrorCode::InvalidArgument, "the token belongs to no submission of this device");
        future = found->second;
    }
    if (std::expected<void, Error> waited = waitFuture(future); !waited)
        return waited;
    {
        std::lock_guard lock(mutex);
        reap();
    }
    return takeError();
#endif
}

bool WebGpuDevice::isFinished(const Token token) {
    if (completed.load() >= token.value)
        return true;
    instance.ProcessEvents();
    return completed.load() >= token.value;
}

std::expected<void, Error> WebGpuDevice::waitIdle() {
#if defined(__EMSCRIPTEN__)
    //! WebGPU keeps each object alive until the GPU work that uses it is done, so a page has nothing to wait for before it lets go.
    instance.ProcessEvents();
    return takeError();
#else
    std::uint64_t last = 0;
    {
        std::lock_guard lock(mutex);
        last = submitted;
    }
    return wait({last, Queue::Graphics});
#endif
}

std::expected<std::shared_ptr<Readback>, Error> openReadback(NoorRHI::Device& device, const std::size_t bytes) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<WebGpuDevice&>(*Backend::Access::get(device));
    auto result = std::make_shared<WebGpuReadback>();
    result->device = owner.shared_from_this();
    result->size = bytes;
    std::lock_guard lock(owner.mutex);
    owner.pushErrorScope();
    const wgpu::BufferDescriptor descriptor{.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, .size = alignUp(bytes + 3, 4)};
    result->buffer = owner.device.CreateBuffer(&descriptor);
    if (std::expected<void, Error> created = owner.popErrorScope("creating a WebGPU readback buffer"); !created)
        return std::unexpected(std::move(created.error()));
    return result;
}

bool WebGpuReadback::isReady() {
    if (!map || recorded)
        return false;
    if (!map->finished)
        device->instance.ProcessEvents();
    return map->finished;
}

std::expected<std::span<const std::byte>, Error> WebGpuReadback::read() {
    if (!map || recorded)
        return fail(ErrorCode::InvalidState, "no submitted command list downloads into the readback");
    if (!map->finished)
        if (std::expected<void, Error> waited = device->waitFuture(future); !waited)
            return std::unexpected(std::move(waited.error()));
    if (std::expected<void, Error> checked = device->takeError(); !checked)
        return std::unexpected(std::move(checked.error()));
    if (map->status != wgpu::MapAsyncStatus::Success)
        return fail(ErrorCode::DeviceLost, "mapping the WebGPU readback failed: " + map->message);
    const auto* mapped = static_cast<const std::byte*>(buffer.GetConstMappedRange(0, buffer.GetSize()));
    return std::span(mapped + head, size);
}

}

namespace NoorRHI {

#if defined(__EMSCRIPTEN__)
//! A browser without WebGPU still creates the instance and fails only inside requestAdapter.
EM_JS(bool, hasNavigatorGpu, (), { return !!navigator.gpu; });

void requestDevice(const DeviceNeeds& needs, std::function<void(std::expected<void, Error>)> ready) {
    Backend::WebGpuGrant& grant = Backend::getGrant();
    grant.needs = needs;
    grant.instance = wgpu::CreateInstance();
    if (!grant.instance || !hasNavigatorGpu())
        return ready(fail(ErrorCode::Unsupported, "this browser has no WebGPU"));
    //! Only an app that asks for the limits of the adapter wakes the fast GPU of a laptop with two.
    const wgpu::RequestAdapterOptions options{.powerPreference = needs.adapterLimits ? wgpu::PowerPreference::HighPerformance : wgpu::PowerPreference::Undefined};
    grant.instance.RequestAdapter(
        &options, wgpu::CallbackMode::AllowSpontaneous,
        [ready = std::move(ready)](const wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, const wgpu::StringView text) {
            if (status != wgpu::RequestAdapterStatus::Success)
                return ready(fail(ErrorCode::Unsupported, "no WebGPU adapter is available: " + Backend::toString(text)));
            Backend::getGrant().adapter = std::move(adapter);
            Backend::WebGpuDeviceRequest request(Backend::getGrant().adapter, Backend::getGrant().needs);
            request.descriptor.SetUncapturedErrorCallback([](const wgpu::Device&, const wgpu::ErrorType type, const wgpu::StringView message) {
                if (const std::shared_ptr<Backend::WebGpuDevice> owner = Backend::getGrant().owner.lock())
                    Backend::recordUncapturedError(*owner, type, message);
            });
            request.descriptor.SetDeviceLostCallback(
                wgpu::CallbackMode::AllowSpontaneous, [](const wgpu::Device&, const wgpu::DeviceLostReason reason, const wgpu::StringView message) {
                    if (const std::shared_ptr<Backend::WebGpuDevice> owner = Backend::getGrant().owner.lock())
                        Backend::recordDeviceLoss(*owner, reason, message);
                });
            Backend::getGrant().adapter.RequestDevice(
                &request.descriptor, wgpu::CallbackMode::AllowSpontaneous,
                [ready](const wgpu::RequestDeviceStatus result, wgpu::Device device, const wgpu::StringView message) {
                    if (result != wgpu::RequestDeviceStatus::Success)
                        return ready(fail(ErrorCode::Unsupported, "the WebGPU device could not be created: " + Backend::toString(message)));
                    Backend::getGrant().device = std::move(device);
                    wgpu::Limits limits;
                    Backend::getGrant().device.GetLimits(&limits);
                    const std::uint64_t probeBytes = std::min({limits.maxBufferSize, limits.maxStorageBufferBindingSize, Backend::largeBufferBytes}) & ~255ull;
                    Backend::getGrant().device.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
                    const wgpu::BufferDescriptor descriptor{.usage = Backend::heapUsage, .size = probeBytes};
                    const wgpu::Buffer probe = Backend::getGrant().device.CreateBuffer(&descriptor);
                    Backend::getGrant().device.PopErrorScope(
                        wgpu::CallbackMode::AllowSpontaneous,
                        [ready, probe](const wgpu::PopErrorScopeStatus status, const wgpu::ErrorType type, const wgpu::StringView) {
                            probe.Destroy();
                            Backend::getGrant().pagedHeap = status == wgpu::PopErrorScopeStatus::Success && type != wgpu::ErrorType::NoError;
                            ready({});
                        });
                });
        });
}
#else
void requestDevice(const DeviceNeeds&, std::function<void(std::expected<void, Error>)> ready) {
    const std::function<void(std::expected<void, Error>)> done = std::move(ready);
    done({});
}
#endif

std::expected<void, Error> Device::open(const DeviceConfig& config) {
    auto opened = std::make_shared<Backend::WebGpuDevice>();
    if (std::expected<void, Error> result = opened->open(config); !result)
        return result;
    backend = std::move(opened);
    return {};
}

}
