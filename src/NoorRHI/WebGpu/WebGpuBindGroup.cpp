#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI::Backend {

std::expected<std::shared_ptr<BindGroup>, Error> openBindGroup(NoorRHI::Device& device, const std::span<const Binding> bindings) {
    auto& owner = static_cast<WebGpuDevice&>(*Access::get(device));
    std::vector<BindingKind> kinds;
    for (const Binding& binding : bindings)
        kinds.push_back(binding.kind);
    std::expected<std::shared_ptr<const WebGpuBindLayout>, Error> layout = owner.getBindLayout(kinds);
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    auto result = std::make_shared<WebGpuBindGroup>();
    result->layout = *layout;
    std::vector<wgpu::BindGroupEntry> entries;
    for (std::uint32_t index = 0; index < bindings.size(); ++index) {
        if (bindings[index].kind == BindingKind::Sampler) {
            const auto& sampler = static_cast<const WebGpuSampler&>(*Access::get(*static_cast<const NoorRHI::Sampler*>(bindings[index].resource)));
            entries.push_back({.binding = index, .sampler = sampler.sampler});
            continue;
        }
        const auto& image = static_cast<const WebGpuImage&>(*Access::get(*static_cast<const NoorRHI::Image*>(bindings[index].resource)));
        if (!image.texture)
            return fail(ErrorCode::Unsupported, "a WebGPU bind group reads only images that own their texture");
        if (bindings[index].kind == BindingKind::Texture && !owner.isFilterable(image.format))
            return fail(ErrorCode::Unsupported, "a Texture of a bind group needs a format that the WebGPU device filters");
        entries.push_back({.binding = index, .textureView = image.createGroupView()});
        result->images.push_back(image.shared_from_this());
    }
    const wgpu::BindGroupDescriptor descriptor{.layout = (*layout)->layout, .entryCount = entries.size(), .entries = entries.data()};
    std::lock_guard lock(owner.mutex);
    owner.pushErrorScope();
    result->group = owner.device.CreateBindGroup(&descriptor);
    if (std::expected<void, Error> created = owner.popErrorScope("creating a WebGPU bind group"); !created)
        return std::unexpected(std::move(created.error()));
    return result;
}

}
