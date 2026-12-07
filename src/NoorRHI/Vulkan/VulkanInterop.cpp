#include <algorithm>
#include <format>

#include "NoorRHI/Device/Interop.h"
#include "NoorRHI/Vulkan/Vulkan.h"

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
//! vulkan.hpp leaves the Win32 entry points out without VK_USE_PLATFORM_WIN32_KHR, so this file calls them through vkGetDeviceProcAddr.
#include <vulkan/vulkan_win32.h>
#endif

namespace NoorRHI::Interop {

namespace {

#if defined(_WIN32)
template <class Function>
std::expected<Function, Error> loadDeviceFunction(const vk::Device device, const char* name) {
    const auto function = reinterpret_cast<Function>(device.getProcAddr(name));
    if (!function)
        return fail(ErrorCode::Unsupported, std::format("the Vulkan device has no {}", name));
    return function;
}

std::expected<ExternalHandle, Error> exportMemory(const vk::Device device, const vk::DeviceMemory memory) {
    std::expected<PFN_vkGetMemoryWin32HandleKHR, Error> get = loadDeviceFunction<PFN_vkGetMemoryWin32HandleKHR>(device, "vkGetMemoryWin32HandleKHR");
    if (!get)
        return std::unexpected(std::move(get.error()));
    const VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR, nullptr, static_cast<VkDeviceMemory>(memory),
                                             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
    HANDLE handle = nullptr;
    if (auto got = Backend::checkVulkan(static_cast<vk::Result>((*get)(static_cast<VkDevice>(device), &info, &handle)), "vkGetMemoryWin32HandleKHR"); !got)
        return std::unexpected(std::move(got.error()));
    return reinterpret_cast<ExternalHandle>(handle);
}

std::expected<ExternalHandle, Error> exportSemaphore(const vk::Device device, const vk::Semaphore semaphore) {
    std::expected<PFN_vkGetSemaphoreWin32HandleKHR, Error> get = loadDeviceFunction<PFN_vkGetSemaphoreWin32HandleKHR>(device, "vkGetSemaphoreWin32HandleKHR");
    if (!get)
        return std::unexpected(std::move(get.error()));
    const VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR, nullptr, static_cast<VkSemaphore>(semaphore),
                                                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT};
    HANDLE handle = nullptr;
    if (auto got = Backend::checkVulkan(static_cast<vk::Result>((*get)(static_cast<VkDevice>(device), &info, &handle)), "vkGetSemaphoreWin32HandleKHR"); !got)
        return std::unexpected(std::move(got.error()));
    return reinterpret_cast<ExternalHandle>(handle);
}
#else
std::expected<ExternalHandle, Error> exportMemory(const vk::Device device, const vk::DeviceMemory memory) {
    std::expected<int, Error> fd = Backend::checkVulkan(device.getMemoryFdKHR({memory, Backend::externalMemoryHandle}), "vkGetMemoryFdKHR");
    if (!fd)
        return std::unexpected(std::move(fd.error()));
    return *fd;
}

std::expected<ExternalHandle, Error> exportSemaphore(const vk::Device device, const vk::Semaphore semaphore) {
    std::expected<int, Error> fd = Backend::checkVulkan(device.getSemaphoreFdKHR({semaphore, Backend::externalSemaphoreHandle}), "vkGetSemaphoreFdKHR");
    if (!fd)
        return std::unexpected(std::move(fd.error()));
    return *fd;
}
#endif

template <class Handle>
std::uintptr_t toAddress(const Handle handle) {
    return reinterpret_cast<std::uintptr_t>(static_cast<typename Handle::CType>(handle));
}

const Backend::VulkanImage* getVulkanImage(const Image& image) {
    return image ? static_cast<const Backend::VulkanImage*>(Backend::Access::get(image)) : nullptr;
}

}

std::expected<DeviceHandles, Error> getDeviceHandles(const Device& device) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    const auto& owner = static_cast<const Backend::VulkanDevice&>(*Backend::Access::get(device));
    const Backend::QueueState& graphics = owner.queues[static_cast<std::size_t>(Queue::Graphics)];
    const auto properties = owner.physicalDevice.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>();
    DeviceHandles handles{
        .instance = toAddress(*owner.instance),
        .physicalDevice = toAddress(owner.physicalDevice),
        .device = toAddress(*owner.device),
        .queue = toAddress(graphics.queue),
        .queueFamily = graphics.family,
        .pipelineCache = toAddress(owner.getPipelineCache(true)),
    };
    std::ranges::copy(properties.get<vk::PhysicalDeviceIDProperties>().deviceUUID, handles.deviceUuid.begin());
    return handles;
}

std::expected<void, Error> savePipelineCache(Device& device) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<Backend::VulkanDevice&>(*Backend::Access::get(device));
    if (!owner.pipelineCache)
        return {};
    return owner.pipelineCache->save();
}

void savePipelineCacheInBackground(Device& device) {
    if (!device)
        return;
    auto& owner = static_cast<Backend::VulkanDevice&>(*Backend::Access::get(device));
    if (!owner.pipelineCache || owner.savePending.exchange(true))
        return;
    owner.compile([&owner] {
        owner.savePending = false;
        static_cast<void>(owner.pipelineCache->save());
    });
}

std::expected<std::uintptr_t, Error> getCommandBuffer(const CommandList& list) {
    auto* vulkanList = static_cast<Backend::VulkanCommandList*>(Backend::Access::get(list));
    if (!vulkanList || vulkanList->closed)
        return fail(ErrorCode::InvalidState, "the command list is not open");
    //! The caller may record anything, so the list waits for all earlier commands and later commands wait for the caller's.
    vulkanList->synchronize(vk::PipelineStageFlagBits2::eAllCommands);
    vulkanList->bound = {};
    vulkanList->boundRoot = ~vk::DeviceAddress{0};
    vulkanList->boundIndices = 0;
    return toAddress(vulkanList->pool.commands);
}

std::expected<std::uintptr_t, Error> getImage(const Image& image) {
    const Backend::VulkanImage* vulkanImage = getVulkanImage(image);
    if (!vulkanImage)
        return fail(ErrorCode::InvalidState, "the image is not open");
    return toAddress(vulkanImage->image);
}

std::expected<std::uintptr_t, Error> getImageView(const Image& image) {
    const Backend::VulkanImage* vulkanImage = getVulkanImage(image);
    if (!vulkanImage)
        return fail(ErrorCode::InvalidState, "the image is not open");
    return toAddress(*vulkanImage->view);
}

std::expected<ExternalImageMemory, Error> exportImageMemory(const Image& image) {
    const Backend::VulkanImage* vulkanImage = getVulkanImage(image);
    if (!vulkanImage || !vulkanImage->externalMemory)
        return fail(ErrorCode::InvalidArgument, "the image was not opened with ImageUsage::ExternalMemory");
    const vk::Device device = *vulkanImage->device->device;
    std::expected<ExternalHandle, Error> handle = exportMemory(device, vulkanImage->externalMemory);
    if (!handle)
        return std::unexpected(std::move(handle.error()));
    return ExternalImageMemory{
        .handle = *handle,
        .allocationSize = device.getImageMemoryRequirements(vulkanImage->image).size,
        .width = vulkanImage->width,
        .height = vulkanImage->height,
        .format = static_cast<std::uint32_t>(vulkanImage->format),
    };
}

std::expected<ExternalHandle, Error> SharedSemaphore::open(Device& opened) {
    close();
    if (!opened)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<Backend::VulkanDevice&>(*Backend::Access::get(opened));
    if (!owner.exportsSemaphores)
        return fail(ErrorCode::Unsupported, std::format("the Vulkan device has no {}", Backend::externalSemaphoreExtension));
    const vk::ExportSemaphoreCreateInfo exportInfo(Backend::externalSemaphoreHandle);
    std::expected<vk::Semaphore, Error> created = Backend::checkVulkan(owner.device->createSemaphore({{}, &exportInfo}), "vkCreateSemaphore");
    if (!created)
        return std::unexpected(std::move(created.error()));
    device = &opened;
    semaphore = toAddress(*created);
    std::expected<ExternalHandle, Error> handle = exportSemaphore(*owner.device, *created);
    if (!handle) {
        close();
        return std::unexpected(std::move(handle.error()));
    }
    return *handle;
}

std::expected<void, Error> SharedSemaphore::signal() {
    if (!semaphore)
        return fail(ErrorCode::InvalidState, "the shared semaphore is not open");
    auto& owner = static_cast<Backend::VulkanDevice&>(*Backend::Access::get(*device));
    std::unique_ptr<Backend::VulkanCommandList> list = owner.openList(Queue::Graphics);
    std::expected<Token, Error> token = owner.submit(*list, {}, {{}, vk::Semaphore(reinterpret_cast<VkSemaphore>(semaphore))});
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

void SharedSemaphore::close() {
    if (!semaphore)
        return;
    auto& owner = static_cast<Backend::VulkanDevice&>(*Backend::Access::get(*device));
    owner.retire([&owner, retired = vk::Semaphore(reinterpret_cast<VkSemaphore>(semaphore))] { owner.device->destroySemaphore(retired); });
    semaphore = 0;
    device = nullptr;
}

std::uint32_t getNativeFormat(const ImageFormat format) {
    return static_cast<std::uint32_t>(Backend::getVulkanFormat(format));
}

}
