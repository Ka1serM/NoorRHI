#include "NoorRHI/Resources/BindGroup.h"

#include <format>

#include "NoorRHI/Core/Backend.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"

namespace NoorRHI {

namespace {

std::expected<void, Error> checkImage(const Image& image, const BindingKind kind) {
    if (!image || !hasUsage(image.getUsage(), ImageUsage::Sampled) || image.getSamples() != 1)
        return fail(ErrorCode::InvalidArgument, "a bind group takes open single-sample images with Sampled usage");
    const FormatInfo info = getFormatInfo(image.getFormat());
    if (info.stencil && !hasDepthAspect(image.getFormat()))
        return fail(ErrorCode::InvalidArgument, "a bind group cannot read a stencil image");
    if (kind == BindingKind::UintTexture && !info.integer)
        return fail(ErrorCode::InvalidArgument, "a UintTexture needs an integer format");
    if (kind != BindingKind::UintTexture && info.integer)
        return fail(ErrorCode::InvalidArgument, "an image of an integer format binds as a UintTexture");
    if (kind == BindingKind::Texture && info.depth)
        return fail(ErrorCode::InvalidArgument, "a depth image binds as a DepthTexture");
    return {};
}

std::expected<void, Error> checkBinding(const Binding& binding) {
    switch (binding.kind) {
    case BindingKind::Texture:
    case BindingKind::UintTexture:
    case BindingKind::DepthTexture:
        if (!binding.resource)
            return fail(ErrorCode::InvalidArgument, "each texture of a bind group needs an image");
        return checkImage(*static_cast<const Image*>(binding.resource), binding.kind);
    case BindingKind::Sampler:
        if (!binding.resource || !*static_cast<const Sampler*>(binding.resource))
            return fail(ErrorCode::InvalidArgument, "each sampler of a bind group needs an open sampler");
        return {};
    }
    return fail(ErrorCode::InvalidArgument, "a bind group struct holds only Texture, UintTexture, DepthTexture and TextureSampler fields");
}

}

std::expected<void, Error> BindGroup::openBindings(Device& device, const std::span<const Binding> bindings) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (bindings.empty() || bindings.size() > maxGroupBindings)
        return fail(ErrorCode::InvalidArgument, std::format("a bind group holds 1 to {} bindings", maxGroupBindings));
    for (std::size_t index = 0; index < bindings.size(); ++index)
        if (std::expected<void, Error> checked = checkBinding(bindings[index]); !checked)
            return fail(checked.error().code, std::format("binding {} of the bind group: {}", index, checked.error().message));
    std::expected<std::shared_ptr<Backend::BindGroup>, Error> opened = Backend::openBindGroup(device, bindings);
    if (!opened)
        return std::unexpected(std::move(opened.error()));
    backend = std::move(*opened);
    return {};
}

}
