#include <algorithm>
#include <bit>
#include <ranges>

#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI::Backend {

namespace {

constexpr std::uint64_t atlasLayerBytes = 4ull << 20;
constexpr std::uint32_t minimumAtlasSize = 256;
constexpr std::uint32_t minimumNode = 4;

PoolKind getPoolKind(const ImageFormat format, const bool float32Filterable) {
    if (getFormatInfo(format).integer)
        return PoolKind::Uint;
    if (getFormatInfo(format).depth)
        return PoolKind::Unfilterable;
    const bool float32 = format == ImageFormat::R32Float || format == ImageFormat::Rg32Float || format == ImageFormat::Rgba32Float;
    return float32 && !float32Filterable ? PoolKind::Unfilterable : PoolKind::Float;
}

//! An sRGB image lives in the pool of its linear format, and the shader decodes it, so the two formats share one binding.
ImageFormat getLinearFormat(const ImageFormat format) {
    switch (format) {
    case ImageFormat::Rgba8Srgb:
        return ImageFormat::Rgba8Unorm;
    case ImageFormat::Bgra8Srgb:
        return ImageFormat::Bgra8Unorm;
    case ImageFormat::Bc1Srgb:
        return ImageFormat::Bc1Unorm;
    case ImageFormat::Bc2Srgb:
        return ImageFormat::Bc2Unorm;
    case ImageFormat::Bc3Srgb:
        return ImageFormat::Bc3Unorm;
    case ImageFormat::Bc7Srgb:
        return ImageFormat::Bc7Unorm;
    default:
        return format;
    }
}

ImageFormat getSrgbFormat(const ImageFormat format) {
    switch (format) {
    case ImageFormat::Rgba8Unorm:
        return ImageFormat::Rgba8Srgb;
    case ImageFormat::Bgra8Unorm:
        return ImageFormat::Bgra8Srgb;
    case ImageFormat::Bc1Unorm:
        return ImageFormat::Bc1Srgb;
    case ImageFormat::Bc2Unorm:
        return ImageFormat::Bc2Srgb;
    case ImageFormat::Bc3Unorm:
        return ImageFormat::Bc3Srgb;
    case ImageFormat::Bc7Unorm:
        return ImageFormat::Bc7Srgb;
    default:
        return ImageFormat::Undefined;
    }
}

std::uint32_t getPhysicalExtent(const ImageFormat format, const std::uint32_t extent, const std::uint32_t level) {
    return static_cast<std::uint32_t>(alignUp(std::max(extent >> level, 1u), getFormatInfo(format).blockExtent));
}

std::uint32_t getAtlasSize(const ImageFormat format, const std::uint32_t limit) {
    const FormatInfo info = getFormatInfo(format);
    std::uint32_t size = minimumAtlasSize;
    while (size * 2 <= limit && std::uint64_t{size} * 2 * size * 2 * info.blockBytes / (info.blockExtent * info.blockExtent) <= atlasLayerBytes)
        size *= 2;
    return std::min(size, limit);
}

std::pair<std::uint32_t, std::uint32_t> getNodeSize(const SampledPool& pool, const std::uint32_t depth) {
    if (!pool.atlas)
        return {pool.width, pool.height};
    const std::uint32_t side = pool.width >> (depth / 2);
    return {depth % 2 == 0 ? side : side / 2, side};
}

std::uint64_t makeNode(const std::uint32_t layer, const std::uint32_t x, const std::uint32_t y) {
    return std::uint64_t{layer} << 32 | std::uint64_t{y} << 16 | x;
}

std::uint32_t getNodeX(const std::uint64_t node) {
    return static_cast<std::uint32_t>(node & 0xffff);
}

std::uint32_t getNodeY(const std::uint64_t node) {
    return static_cast<std::uint32_t>((node >> 16) & 0xffff);
}

std::uint32_t getNodeLayer(const std::uint64_t node) {
    return static_cast<std::uint32_t>(node >> 32);
}

void copyLayers(const wgpu::CommandEncoder& encoder, const wgpu::Texture& source, const wgpu::Texture& destination, const std::uint32_t mipLevel,
                const wgpu::Extent3D& size) {
    const wgpu::TexelCopyTextureInfo from{.texture = source, .mipLevel = mipLevel};
    const wgpu::TexelCopyTextureInfo to{.texture = destination, .mipLevel = mipLevel};
    encoder.CopyTextureToTexture(&from, &to, &size);
}

}

std::expected<void, Error> WebGpuDevice::growSampledPool(SampledPool& pool) {
    const std::uint32_t limit = std::min(limits.maxTextureArrayLayers, (1u << 24) - 1);
    if (pool.capacity >= limit)
        return fail(ErrorCode::OutOfMemory, "a WebGPU texture pool holds at most " + std::to_string(limit) + " layers");
    //! A pool of window-sized targets grows by one layer, as each layer holds a whole target and an app has only a few of them.
    return resizeSampledPool(pool, std::min(pool.atlas ? std::max(pool.capacity * 2, 1u) : pool.capacity + 1, limit));
}

std::expected<void, Error> WebGpuDevice::resizeSampledPool(SampledPool& pool, const std::uint32_t capacity) {
    wgpu::TextureUsage usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
    if (isRenderable(pool.format))
        usage |= wgpu::TextureUsage::RenderAttachment;
    pushErrorScope();
    //! The sRGB view renders the mip levels of an sRGB image in linear light.
    const wgpu::TextureFormat srgbFormat = getWebGpuFormat(getSrgbFormat(pool.format));
    const wgpu::TextureDescriptor descriptor{.label = "NoorRHI sampled pool",
                                             .usage = usage,
                                             .size = {pool.width, pool.height, capacity},
                                             .format = getWebGpuFormat(pool.format),
                                             .mipLevelCount = pool.mipLevels,
                                             .viewFormatCount = srgbFormat == wgpu::TextureFormat::Undefined ? 0u : 1u,
                                             .viewFormats = &srgbFormat};
    wgpu::Texture grown = device.CreateTexture(&descriptor);
    if (pool.texture) {
        const wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        for (std::uint32_t level = 0; level < pool.mipLevels; ++level)
            copyLayers(encoder, pool.texture, grown, level,
                       {getPhysicalExtent(pool.format, pool.width, level), getPhysicalExtent(pool.format, pool.height, level), std::min(pool.capacity, capacity)});
        const wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    }
    wgpu::TextureComponentSwizzleDescriptor swizzle;
    swizzle.swizzle = {.r = wgpu::ComponentSwizzle::R, .g = wgpu::ComponentSwizzle::R, .b = wgpu::ComponentSwizzle::R, .a = wgpu::ComponentSwizzle::One};
    const wgpu::TextureViewDescriptor viewDescriptor{.nextInChain = pool.format == ImageFormat::L8Unorm ? &swizzle : nullptr,
                                                     .dimension = wgpu::TextureViewDimension::e2DArray};
    wgpu::TextureView view = grown.CreateView(&viewDescriptor);
    if (std::expected<void, Error> created = popErrorScope("growing a WebGPU texture pool"); !created)
        return created;
    for (std::uint32_t layer = pool.capacity; layer < capacity; ++layer)
        pool.freeNodes[0].insert(makeNode(layer, 0, 0));
    for (std::uint32_t layer = capacity; layer < pool.capacity; ++layer)
        pool.freeNodes[0].erase(makeNode(layer, 0, 0));
    //! Lists bind the pools when they are submitted, so the old texture serves only submitted work, which the browser finishes before it frees the texture.
    if (pool.texture)
        pool.texture.Destroy();
    pool.texture = std::move(grown);
    pool.view = std::move(view);
    pool.capacity = capacity;
    ++version;
    return {};
}

std::expected<std::uint64_t, Error> WebGpuDevice::allocateNode(SampledPool& pool, const std::uint32_t depth) {
    std::set<std::uint64_t>& free = pool.freeNodes[depth];
    if (!free.empty())
        return free.extract(free.begin()).value();
    if (depth == 0) {
        if (std::expected<void, Error> grown = growSampledPool(pool); !grown)
            return std::unexpected(std::move(grown.error()));
        return allocateNode(pool, 0);
    }
    const std::expected<std::uint64_t, Error> parent = allocateNode(pool, depth - 1);
    if (!parent)
        return parent;
    const auto [width, height] = getNodeSize(pool, depth);
    const bool vertical = depth % 2 == 0;
    free.insert(makeNode(getNodeLayer(*parent), getNodeX(*parent) + (vertical ? 0 : width), getNodeY(*parent) + (vertical ? height : 0)));
    return parent;
}

std::expected<SampledSlot, Error> WebGpuDevice::allocateSampled(const ImageFormat format, const std::uint32_t width, const std::uint32_t height,
                                                                const std::uint32_t mipLevels, const bool targetShadow) {
    std::lock_guard lock(mutex);
    const FormatInfo info = getFormatInfo(format);
    const ImageFormat poolFormat = getLinearFormat(format);
    const std::uint32_t limit = std::bit_floor(limits.maxTextureDimension2D);
    const bool mipped = mipLevels > 1;
    std::uint32_t nodeWidth = std::max(std::bit_ceil(width), minimumNode);
    std::uint32_t nodeHeight = std::max(std::bit_ceil(height), minimumNode);
    if (mipped)
        nodeWidth = nodeHeight = std::max(nodeWidth, nodeHeight);
    const std::uint32_t atlasSide = getAtlasSize(format, limit);
    //! A power-of-two node would waste up to three quarters of a window-sized target, and the few target sizes share their pools well.
    const bool atlas = !info.depth && (mipped || !targetShadow || std::max(nodeWidth, nodeHeight) <= atlasSide);
    const std::uint32_t side = std::max({atlasSide, nodeWidth, nodeHeight});
    if (atlas && side > limit)
        return fail(ErrorCode::Unsupported, "the image needs a WebGPU texture larger than the device allows");
    const std::uint32_t poolWidth = atlas ? side : width;
    const std::uint32_t poolHeight = atlas ? side : height;
    //! Every atlas pool has the full mip chain, so the images with and without mip levels of a format share it.
    const std::uint32_t poolLevels = !atlas ? 1 : static_cast<std::uint32_t>(std::bit_width(side)) - (info.blockExtent > 1 ? 2 : 0);

    const PoolBindings range = sampledRanges[static_cast<std::size_t>(getPoolKind(format, float32Filterable))];
    const auto bindings = std::views::iota(range.first, range.first + range.count);
    const auto matches = [&](const std::uint32_t binding) {
        const SampledPool& pool = sampledPools[binding];
        return pool.format == poolFormat && pool.atlas == atlas && pool.width >= poolWidth && pool.height >= poolHeight;
    };
    auto found = std::ranges::find_if(bindings, matches);
    if (found == bindings.end())
        found = std::ranges::find_if(bindings, [this](const std::uint32_t binding) { return sampledPools[binding].format == ImageFormat::Undefined; });
    if (found == bindings.end())
        return fail(ErrorCode::Unsupported, "all " + std::to_string(range.count) + " WebGPU texture pools of this kind hold other formats or sizes");
    if (freeTextureIndices.empty() && nextTextureIndex == textureTableCapacity)
        return fail(ErrorCode::OutOfMemory, "the WebGPU texture table holds at most " + std::to_string(textureTableCapacity - 1) + " sampled images");

    SampledPool& pool = sampledPools[*found];
    if (pool.format == ImageFormat::Undefined) {
        pool.format = poolFormat;
        pool.width = poolWidth;
        pool.height = poolHeight;
        pool.mipLevels = poolLevels;
        pool.atlas = atlas;
        pool.freeNodes.resize(atlas ? 2 * (std::bit_width(side / minimumNode) - 1) + 1 : 1);
    }
    std::uint32_t depth = 0;
    for (std::uint32_t next = 1; next < pool.freeNodes.size(); ++next) {
        const auto [fitWidth, fitHeight] = getNodeSize(pool, next);
        if (fitWidth < nodeWidth || fitHeight < nodeHeight)
            break;
        if (!mipped || next % 2 == 0)
            depth = next;
    }
    std::expected<std::uint64_t, Error> node = allocateNode(pool, depth);
    if (!node) {
        if (pool.used == 0)
            pool = {};
        return std::unexpected(std::move(node.error()));
    }
    ++pool.used;
    const std::uint32_t nodeSide = std::min(getNodeSize(pool, depth).first, getNodeSize(pool, depth).second);
    const std::uint32_t storedLevels = info.blockExtent > 1 ? static_cast<std::uint32_t>(std::bit_width(nodeSide)) - 2 : mipLevels;
    SampledSlot slot{.binding = *found,
                     .layer = getNodeLayer(*node),
                     .x = getNodeX(*node),
                     .y = getNodeY(*node),
                     .depth = depth,
                     .levels = std::min({mipLevels, pool.mipLevels, storedLevels})};
    if (!freeTextureIndices.empty()) {
        slot.index = freeTextureIndices.back();
        freeTextureIndices.pop_back();
    } else {
        slot.index = nextTextureIndex++;
    }
    const std::array<std::uint32_t, 4> entry{slot.binding | slot.layer << 8, slot.x | slot.y << 16, width | height << 16, slot.levels | (poolFormat != format ? srgbEntryBit : 0u)};
    queue.WriteBuffer(heaps[0].pages[0], textureTableAddress + std::uint64_t{slot.index} * sizeof(entry), entry.data(), sizeof(entry));
    return slot;
}

void WebGpuDevice::releaseSampled(const SampledSlot& slot) {
    std::lock_guard lock(mutex);
    SampledPool& pool = sampledPools[slot.binding];
    freeTextureIndices.push_back(slot.index);
    std::uint64_t node = makeNode(slot.layer, slot.x, slot.y);
    std::uint32_t depth = slot.depth;
    for (; depth > 0; --depth) {
        const auto [width, height] = getNodeSize(pool, depth);
        const bool vertical = depth % 2 == 0;
        const std::uint32_t x = getNodeX(node);
        const std::uint32_t y = getNodeY(node);
        const std::uint64_t buddy = makeNode(slot.layer, vertical ? x : x ^ width, vertical ? y ^ height : y);
        if (pool.freeNodes[depth].erase(buddy) == 0)
            break;
        node = makeNode(slot.layer, vertical ? x : x & ~width, vertical ? y & ~height : y);
    }
    pool.freeNodes[depth].insert(node);
    trimPending = true;
    if (--pool.used != 0)
        return;
    pool.texture.Destroy();
    pool = {};
    ++version;
}

std::expected<void, Error> WebGpuDevice::resizeStoragePool(StoragePool& pool, const std::uint32_t width, const std::uint32_t height,
                                                           const std::uint32_t capacity) {
    pushErrorScope();
    const wgpu::TextureDescriptor descriptor{.label = "NoorRHI storage pool",
                                             .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopySrc
                                                      | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::RenderAttachment,
                                             .size = {width, height, capacity},
                                             .format = pool.format};
    wgpu::Texture grown = device.CreateTexture(&descriptor);
    if (pool.texture) {
        const wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        copyLayers(encoder, pool.texture, grown, 0, {std::min(pool.width, width), std::min(pool.height, height), std::min(pool.capacity, capacity)});
        const wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    }
    const wgpu::TextureViewDescriptor viewDescriptor{.dimension = wgpu::TextureViewDimension::e2DArray};
    wgpu::TextureView view = grown.CreateView(&viewDescriptor);
    if (std::expected<void, Error> created = popErrorScope("growing a WebGPU storage pool"); !created)
        return created;
    if (pool.texture)
        pool.texture.Destroy();
    pool.texture = std::move(grown);
    pool.view = std::move(view);
    pool.width = width;
    pool.height = height;
    pool.capacity = capacity;
    ++version;
    return {};
}

std::expected<std::uint32_t, Error> WebGpuDevice::allocateStorageLayer(const std::uint32_t binding, const std::uint32_t width, const std::uint32_t height) {
    std::lock_guard lock(mutex);
    const std::uint32_t index = binding - storagePoolBindings.first;
    StoragePool& pool = storagePools[index];
    const bool reuse = !pool.freeLayers.empty();
    const std::uint32_t layer = reuse ? pool.freeLayers.back() : pool.nextLayer;
    if (layer >= storageLayerCapacity)
        return fail(ErrorCode::Unsupported, "a WebGPU storage format holds at most " + std::to_string(storageLayerCapacity) + " storage images");
    const std::uint32_t capacity = layer < pool.capacity ? pool.capacity : std::min(std::max(1u, pool.capacity * 2), storageLayerCapacity);
    if (capacity != pool.capacity || width > pool.width || height > pool.height)
        if (std::expected<void, Error> grown = resizeStoragePool(pool, std::max(width, pool.width), std::max(height, pool.height), capacity); !grown)
            return std::unexpected(std::move(grown.error()));
    if (reuse)
        pool.freeLayers.pop_back();
    else
        ++pool.nextLayer;
    if (pool.extents.size() <= layer)
        pool.extents.resize(layer + 1);
    pool.extents[layer] = {width, height};
    const std::array<std::uint32_t, 2> extent{width, height};
    queue.WriteBuffer(heaps[0].pages[0], storageExtentAddress + (std::uint64_t{index} * storageLayerCapacity + layer) * sizeof(extent), extent.data(),
                      sizeof(extent));
    return layer;
}

void WebGpuDevice::releaseStorageLayer(const std::uint32_t binding, const std::uint32_t layer) {
    std::lock_guard lock(mutex);
    StoragePool& pool = storagePools[binding - storagePoolBindings.first];
    pool.freeLayers.push_back(layer);
    pool.extents[layer] = {};
    trimPending = true;
}

std::expected<void, Error> WebGpuDevice::trimStoragePool(StoragePool& pool) {
    if (!pool.texture)
        return {};
    std::uint32_t layers = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    for (std::uint32_t layer = 0; layer < pool.extents.size(); ++layer) {
        if (pool.extents[layer][0] == 0)
            continue;
        layers = layer + 1;
        width = std::max(width, pool.extents[layer][0]);
        height = std::max(height, pool.extents[layer][1]);
    }
    //! A quarter more layers than the live images hold, and the trim only when they need half the pool, so an image made each frame does not resize it each frame.
    const std::uint32_t capacity = layers + layers / 4;
    if (std::uint64_t{capacity} * width * height * 2 > std::uint64_t{pool.capacity} * pool.width * pool.height)
        return {};
    std::erase_if(pool.freeLayers, [layers](const std::uint32_t layer) { return layer >= layers; });
    pool.extents.resize(layers);
    pool.nextLayer = layers;
    if (layers != 0)
        return resizeStoragePool(pool, width, height, capacity);
    pool.texture.Destroy();
    pool.texture = nullptr;
    pool.view = nullptr;
    pool.width = 0;
    pool.height = 0;
    pool.capacity = 0;
    ++version;
    return {};
}

std::expected<void, Error> WebGpuDevice::trimSampledPool(SampledPool& pool) {
    std::uint32_t layers = pool.capacity;
    while (layers > 1 && pool.freeNodes[0].contains(makeNode(layers - 1, 0, 0)))
        --layers;
    const std::uint32_t capacity = layers + layers / 4;
    if (capacity * 2 > pool.capacity)
        return {};
    return resizeSampledPool(pool, capacity);
}

TextureRegion WebGpuDevice::getPrimary(const WebGpuImage& image) const {
    if (image.storageBinding != 0)
        return {storagePools[image.storageBinding - storagePoolBindings.first].texture, image.storageLayer};
    if (image.texture)
        return {image.texture, 0};
    return getSampled(image);
}

TextureRegion WebGpuDevice::getSampled(const WebGpuImage& image) const {
    return {sampledPools[image.sampled.binding].texture, image.sampled.layer, image.sampled.x, image.sampled.y};
}

void WebGpuDevice::markWritten(const BindingSet& written) {
    for (WebGpuImage* image : shadowedImages)
        if (image->storageBinding != 0 && written[image->storageBinding])
            image->shadowStale = true;
}

bool WebGpuDevice::hasStaleShadows(const BindingSet& sampled) const {
    return std::ranges::any_of(shadowedImages, [&sampled](const WebGpuImage* image) { return image->needsShadowRefresh(sampled); });
}

void WebGpuDevice::refreshShadows(const wgpu::CommandEncoder& encoder, const BindingSet& sampled) {
    for (WebGpuImage* image : shadowedImages) {
        if (!image->needsShadowRefresh(sampled))
            continue;
        const TextureRegion primary = getPrimary(*image);
        const TextureRegion sampled = getSampled(*image);
        for (std::uint32_t level = 0; level < std::min(image->getPrimaryLevels(), image->sampled.levels); ++level) {
            const wgpu::TexelCopyTextureInfo from{
                .texture = primary.texture, .mipLevel = level, .origin = {primary.x >> level, primary.y >> level, primary.layer}};
            const wgpu::TexelCopyTextureInfo to{.texture = sampled.texture, .mipLevel = level, .origin = {sampled.x >> level, sampled.y >> level, sampled.layer}};
            const wgpu::Extent3D size{image->widthOf(level), image->heightOf(level), 1};
            encoder.CopyTextureToTexture(&from, &to, &size);
        }
        image->shadowStale = false;
    }
}

wgpu::TextureView WebGpuImage::createGroupView() const {
    wgpu::TextureComponentSwizzleDescriptor swizzle;
    swizzle.swizzle = {.r = wgpu::ComponentSwizzle::R, .g = wgpu::ComponentSwizzle::R, .b = wgpu::ComponentSwizzle::R, .a = wgpu::ComponentSwizzle::One};
    const wgpu::TextureViewDescriptor descriptor{.nextInChain = format == ImageFormat::L8Unorm ? &swizzle : nullptr,
                                                 .format = nativeFormat,
                                                 .dimension = wgpu::TextureViewDimension::e2D,
                                                 .mipLevelCount = mipLevels,
                                                 .arrayLayerCount = 1,
                                                 .aspect = getFormatInfo(format).depth ? wgpu::TextureAspect::DepthOnly : wgpu::TextureAspect::All};
    return texture.CreateView(&descriptor);
}

const wgpu::TextureView& WebGpuImage::viewOf(const TextureRegion& region, const std::uint32_t level) const {
    if (viewTexture.Get() != region.texture.Get() || viewLayer != region.layer) {
        views.clear();
        viewTexture = region.texture;
        viewLayer = region.layer;
    }
    if (views.size() <= level)
        views.resize(level + 1);
    wgpu::TextureView& view = views[level];
    if (view)
        return view;
    const wgpu::TextureViewDescriptor descriptor{.format = nativeFormat,
                                                 .dimension = wgpu::TextureViewDimension::e2D,
                                                 .baseMipLevel = level,
                                                 .mipLevelCount = 1,
                                                 .baseArrayLayer = region.layer,
                                                 .arrayLayerCount = 1};
    view = region.texture.CreateView(&descriptor);
    return view;
}

}
