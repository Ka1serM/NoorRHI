#include "NoorRHI/Resources/Buffer.h"

#include <bit>

#include "NoorRHI/Vulkan/Vulkan.h"

namespace NoorRHI::Backend {

std::expected<std::shared_ptr<Buffer>, Error> openBuffer(NoorRHI::Device& device, const std::size_t bytes, const std::size_t alignment, BufferMemory) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<VulkanDevice&>(*Backend::Access::get(device));
    std::expected<Allocation, Error> memory = owner.allocate(bytes, MemoryKind::Device, std::max(alignment, argumentAlignment));
    if (!memory)
        return std::unexpected(std::move(memory.error()));
    auto result = std::make_shared<VulkanBuffer>();
    result->device = owner.shared_from_this();
    result->memory = *memory;
    result->address = memory->address;
    result->size = bytes;
    return result;
}

namespace {

//! Host memory that the device reads in place; the import covers the aligned pages around the bytes.
struct VulkanHostBuffer final : Buffer {
    ~VulkanHostBuffer() override {
        device->retire([owner = device.get(), buffer = buffer, memory = memory] {
            owner->device->destroyBuffer(buffer);
            owner->device->freeMemory(memory);
        });
    }

    std::expected<void, Error> upload(std::span<const std::byte>, std::size_t) override {
        return fail(ErrorCode::InvalidState, "a host buffer reads its memory in place");
    }
    std::expected<void, Error> clear() override { return fail(ErrorCode::InvalidState, "a host buffer reads its memory in place"); }
    std::expected<void, Error> download(std::span<std::byte>, std::size_t) override {
        return fail(ErrorCode::InvalidState, "a host buffer reads its memory in place");
    }

    std::shared_ptr<VulkanDevice> device;
    vk::Buffer buffer;
    vk::DeviceMemory memory;
};

}

std::expected<std::shared_ptr<Buffer>, Error> openHostBuffer(NoorRHI::Device& device, const void* data, const std::size_t bytes) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<VulkanDevice&>(*Backend::Access::get(device));
    if (owner.hostImportAlignment == 0)
        return fail(ErrorCode::Unsupported, "the device cannot read host memory in place");
    const std::uintptr_t alignment = owner.hostImportAlignment;
    const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(data) & ~(alignment - 1);
    const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(data) + bytes + alignment - 1) & ~(alignment - 1);
    void* pointer = reinterpret_cast<void*>(start);
    constexpr auto handleType = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
    vk::MemoryHostPointerPropertiesEXT hostProperties;
    if (std::expected<void, Error> queried =
            checkVulkan(owner.device->getMemoryHostPointerPropertiesEXT(handleType, pointer, &hostProperties), "vkGetMemoryHostPointerPropertiesEXT");
        !queried)
        return std::unexpected(std::move(queried.error()));
    const vk::ExternalMemoryBufferCreateInfo external(handleType);
    const vk::BufferCreateInfo info({}, end - start,
                                    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress |
                                        vk::BufferUsageFlagBits::eTransferSrc,
                                    owner.getSharing(), owner.sharedFamilies, &external);
    std::expected<vk::UniqueBuffer, Error> buffer = checkVulkan(owner.device->createBufferUnique(info), "vkCreateBuffer");
    if (!buffer)
        return std::unexpected(std::move(buffer.error()));
    const vk::MemoryRequirements requirements = owner.device->getBufferMemoryRequirements(buffer->get());
    const std::uint32_t typeBits = requirements.memoryTypeBits & hostProperties.memoryTypeBits;
    if (typeBits == 0)
        return fail(ErrorCode::Unsupported, "no memory type both holds the buffer and imports the host memory");
    const vk::ImportMemoryHostPointerInfoEXT import(handleType, pointer);
    const vk::MemoryAllocateFlagsInfo flags(vk::MemoryAllocateFlagBits::eDeviceAddress, 0, &import);
    std::expected<vk::UniqueDeviceMemory, Error> memory = checkVulkan(
        owner.device->allocateMemoryUnique({end - start, static_cast<std::uint32_t>(std::countr_zero(typeBits)), &flags}), "vkAllocateMemory");
    if (!memory)
        return std::unexpected(std::move(memory.error()));
    if (std::expected<void, Error> bound = checkVulkan(owner.device->bindBufferMemory(buffer->get(), memory->get(), 0), "vkBindBufferMemory"); !bound)
        return std::unexpected(std::move(bound.error()));
    auto result = std::make_shared<VulkanHostBuffer>();
    result->device = owner.shared_from_this();
    result->address = owner.device->getBufferAddress({buffer->get()}) + (reinterpret_cast<std::uintptr_t>(data) - start);
    result->buffer = buffer->release();
    result->memory = memory->release();
    return result;
}

VulkanBuffer::~VulkanBuffer() {
    device->retire([owner = device.get(), allocation = memory] { owner->release(allocation); });
}

std::expected<void, Error> VulkanBuffer::upload(const std::span<const std::byte> data, const std::size_t offset) {
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        std::expected<Placement, Error> staged = list.place(data);
        if (!staged)
            return static_cast<void>(list.check(false, staged.error().code, staged.error().message));
        list.synchronizeCopy({}, std::array{CopyRange{0, memory.address + offset, memory.address + offset + data.size()}});
        list.pool.commands.copyBuffer(staged->buffer, memory.buffer, vk::BufferCopy(staged->offset, memory.offset + offset, data.size()));
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->limitUploads(*token, data.size());
}

std::expected<void, Error> VulkanBuffer::clear() {
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        list.synchronizeCopy({}, std::array{CopyRange{0, memory.address, memory.address + size}});
        list.pool.commands.fillBuffer(memory.buffer, memory.offset, (size + 3) / 4 * 4, 0);
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Error> VulkanBuffer::download(const std::span<std::byte> destination, const std::size_t offset) {
    return device->download(destination, [&](const vk::CommandBuffer commands, const Allocation& staging) {
        commands.copyBuffer(memory.buffer, staging.buffer, vk::BufferCopy(memory.offset + offset, staging.offset, destination.size()));
    });
}

std::expected<std::shared_ptr<Readback>, Error> openReadback(NoorRHI::Device& device, const std::size_t bytes) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<VulkanDevice&>(*Backend::Access::get(device));
    std::expected<Allocation, Error> memory = owner.allocate(bytes, MemoryKind::Readback);
    if (!memory)
        return std::unexpected(std::move(memory.error()));
    auto result = std::make_shared<VulkanReadback>();
    result->device = owner.shared_from_this();
    result->memory = *memory;
    result->size = bytes;
    return result;
}

VulkanReadback::~VulkanReadback() {
    device->retire([owner = device.get(), allocation = memory] { owner->release(allocation); });
}

bool VulkanReadback::isReady() {
    return token && device->isFinished(token);
}

std::expected<std::span<const std::byte>, Error> VulkanReadback::read() {
    if (!token)
        return fail(ErrorCode::InvalidState, "no submitted command list downloads into the readback");
    if (std::expected<void, Error> waited = device->wait(token); !waited)
        return std::unexpected(std::move(waited.error()));
    return std::span<const std::byte>(memory.mapped, size);
}

}
