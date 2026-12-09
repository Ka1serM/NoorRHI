#include "NoorRHI/Resources/Image.h"

#include <algorithm>
#include <bit>

#include "NoorRHI/Core/Backend.h"

namespace NoorRHI {

std::expected<void, Error> Backend::checkImageDesc(const ImageDesc& desc) {
    const FormatInfo info = getFormatInfo(desc.format);
    const bool attachmentOnly = !hasUsage(desc.usage, ImageUsage::Sampled) && !hasUsage(desc.usage, ImageUsage::Bindless)
                                && !hasUsage(desc.usage, ImageUsage::Storage) && !hasUsage(desc.usage, ImageUsage::ExternalMemory);
    if (desc.width == 0 || desc.height == 0)
        return fail(ErrorCode::InvalidArgument, "an image needs a width and a height");
    if (desc.format == ImageFormat::Undefined)
        return fail(ErrorCode::InvalidArgument, "an image needs a format");
    if (hasUsage(desc.usage, ImageUsage::DepthAttachment) != info.depth)
        return fail(ErrorCode::InvalidArgument, "depth formats need DepthAttachment usage and DepthAttachment usage needs a depth format");
    if (info.stencil && !attachmentOnly)
        return fail(ErrorCode::InvalidArgument, "stencil images are attachments only");
    if (desc.mipLevels == 0 || desc.mipLevels > static_cast<std::uint32_t>(std::bit_width(std::max(desc.width, desc.height))))
        return fail(ErrorCode::InvalidArgument, "the mip level count must be between one and the full chain of the extent");
    if (desc.mipLevels > 1 && !canHaveMipChain(desc.usage))
        return fail(ErrorCode::InvalidArgument, "only images with no usage but Sampled, Bindless and ColorAttachment have mip chains");
    if (info.blockExtent > 1 && !isTextureOnly(desc.usage))
        return fail(ErrorCode::InvalidArgument, "block-compressed images have no usage but Sampled and Bindless");
    if (desc.depth == 0)
        return fail(ErrorCode::InvalidArgument, "an image needs a depth");
    if (desc.depth > 1) {
        constexpr auto volumeUsage = static_cast<std::uint32_t>(ImageUsage::Sampled | ImageUsage::Bindless | ImageUsage::Storage);
        if ((static_cast<std::uint32_t>(desc.usage) & ~volumeUsage) != 0 || desc.mipLevels != 1 || desc.samples != 1 || info.blockExtent > 1 || info.depth)
            return fail(ErrorCode::InvalidArgument, "a 3D image has one level and one sample, no usage but Sampled, Bindless and Storage, and a plain color format");
    }
    if (desc.samples != 1 && desc.samples != 4)
        return fail(ErrorCode::InvalidArgument, "an image has 1 or 4 samples");
    if (desc.samples > 1 && (!attachmentOnly || desc.mipLevels > 1 || info.integer))
        return fail(ErrorCode::InvalidArgument, "multisampled images are single-level attachments of a non-integer format");
    return {};
}

std::expected<void, Error> Image::upload(const std::span<const std::byte> pixels) {
    const bool baseLevel = pixels.size() == getLevelByteSize(format, width, height) * depth;
    if (!backend || (!baseLevel && pixels.size() != getByteSize()))
        return fail(ErrorCode::InvalidArgument, "the upload must hold the base level or the whole mip chain of the image");
    const FormatInfo info = getFormatInfo(format);
    if (samples > 1 || info.depth)
        return fail(ErrorCode::InvalidArgument, "multisampled and depth images take no uploads");
    const std::uint32_t levels = baseLevel ? 1 : mipLevels;
    if (levels < mipLevels && (info.blockExtent > 1 || info.integer))
        return fail(ErrorCode::InvalidArgument, "block-compressed and integer images upload their whole mip chain");
    return backend->upload(pixels, levels);
}

std::expected<void, Error> Image::download(const std::span<std::byte> destination, const std::uint32_t level) const {
    return download(destination, {.width = std::max(width >> level, 1u), .height = std::max(height >> level, 1u)}, level);
}

std::expected<void, Error> Image::download(const std::span<std::byte> destination, const Rect region, const std::uint32_t level) const {
    if (!backend || region.x < 0 || region.y < 0 || level >= mipLevels)
        return fail(ErrorCode::InvalidArgument, "the download region exceeds the image");
    if (depth > 1)
        return fail(ErrorCode::Unsupported, "a 3D image does not download");
    const std::uint32_t width = std::max(this->width >> level, 1u);
    const std::uint32_t height = std::max(this->height >> level, 1u);
    const auto x = static_cast<std::uint32_t>(region.x);
    const auto y = static_cast<std::uint32_t>(region.y);
    const std::uint32_t regionWidth = region.width;
    const std::uint32_t regionHeight = region.height;
    if (regionWidth == 0 || regionHeight == 0 || x >= width || y >= height || regionWidth > width - x || regionHeight > height - y)
        return fail(ErrorCode::InvalidArgument, "the download region exceeds the image");
    if (samples > 1)
        return fail(ErrorCode::InvalidArgument, "multisampled images cannot be downloaded");
    if (getFormatInfo(format).blockExtent > 1 && (x != 0 || y != 0 || regionWidth != width || regionHeight != height))
        return fail(ErrorCode::InvalidArgument, "block-compressed images download only as a whole level");
    if (destination.size() != getLevelByteSize(format, regionWidth, regionHeight))
        return fail(ErrorCode::InvalidArgument, "the destination must match the size of the region");
    return backend->download(x, y, regionWidth, regionHeight, level, destination);
}

}
