#include <algorithm>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRHI/Vulkan/Vulkan.h"

namespace NoorRHI::Backend {

VulkanBindGroup::~VulkanBindGroup() {
    if (!device || !pool)
        return;
    device->retire([owner = device.get(), pool = this->pool] { owner->device->destroyDescriptorPool(pool); });
}

std::expected<std::shared_ptr<BindGroup>, Error> openBindGroup(NoorRHI::Device& device, const std::span<const Binding> bindings) {
    auto& owner = static_cast<VulkanDevice&>(*Access::get(device));
    std::vector<BindingKind> kinds;
    kinds.reserve(bindings.size());
    for (const Binding& binding : bindings)
        kinds.push_back(binding.kind);
    std::expected<std::shared_ptr<const BindLayout>, Error> layout = owner.getBindLayout(kinds);
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    const auto samplers = static_cast<std::uint32_t>(std::ranges::count(kinds, BindingKind::Sampler));
    const auto textures = static_cast<std::uint32_t>(kinds.size()) - samplers;
    std::vector<vk::DescriptorPoolSize> sizes;
    if (samplers != 0)
        sizes.emplace_back(vk::DescriptorType::eSampler, samplers);
    if (textures != 0)
        sizes.emplace_back(vk::DescriptorType::eSampledImage, textures);
    auto result = std::make_shared<VulkanBindGroup>();
    result->device = owner.shared_from_this();
    result->layout = *layout;
    std::expected<vk::DescriptorPool, Error> pool = checkVulkan(owner.device->createDescriptorPool({{}, 1, sizes}), "vkCreateDescriptorPool");
    if (!pool)
        return std::unexpected(std::move(pool.error()));
    result->pool = *pool;
    const vk::DescriptorSetLayout setLayout = *static_cast<const VulkanBindLayout&>(**layout).layout;
    std::expected<std::vector<vk::DescriptorSet>, Error> sets = checkVulkan(owner.device->allocateDescriptorSets({result->pool, setLayout}), "vkAllocateDescriptorSets");
    if (!sets)
        return std::unexpected(std::move(sets.error()));
    result->set = sets->front();

    std::vector<vk::DescriptorImageInfo> infos;
    infos.reserve(bindings.size());
    for (const Binding& binding : bindings) {
        if (binding.kind == BindingKind::Sampler) {
            std::shared_ptr<Sampler> sampler = Access::share(*static_cast<const NoorRHI::Sampler*>(binding.resource));
            infos.emplace_back(static_cast<const VulkanSampler&>(*sampler).sampler);
            result->samplers.push_back(std::move(sampler));
            continue;
        }
        std::shared_ptr<Image> image = Access::share(*static_cast<const NoorRHI::Image*>(binding.resource));
        infos.emplace_back(vk::Sampler{}, *static_cast<const VulkanImage&>(*image).sampledView, vk::ImageLayout::eGeneral);
        result->images.push_back(std::move(image));
    }
    std::vector<vk::WriteDescriptorSet> writes;
    writes.reserve(bindings.size());
    for (std::uint32_t index = 0; index < bindings.size(); ++index)
        writes.emplace_back(result->set, index, 0, 1, bindings[index].kind == BindingKind::Sampler ? vk::DescriptorType::eSampler : vk::DescriptorType::eSampledImage,
                            &infos[index]);
    owner.device->updateDescriptorSets(writes, {});
    return result;
}

}
