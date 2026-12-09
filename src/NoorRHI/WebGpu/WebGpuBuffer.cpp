#include <cstring>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI::Backend {

std::expected<std::shared_ptr<Buffer>, Error> openBuffer(NoorRHI::Device& device, const std::size_t bytes, const std::size_t alignment,
                                                         const BufferMemory memory) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<WebGpuDevice&>(*Backend::Access::get(device));
    std::expected<std::uint64_t, Error> offset = owner.allocate(memory, alignUp(bytes, 4), std::max(alignment, argumentAlignment));
    if (!offset)
        return std::unexpected(std::move(offset.error()));
    auto result = std::make_shared<WebGpuBuffer>();
    result->device = owner.shared_from_this();
    result->address = *offset;
    result->size = bytes;
    return result;
}

std::expected<std::shared_ptr<Buffer>, Error> openHostBuffer(NoorRHI::Device&, const void*, std::size_t) {
    return fail(ErrorCode::Unsupported, "WebGPU cannot read host memory in place");
}

WebGpuBuffer::~WebGpuBuffer() {
    if (device)
        device->release(address, alignUp(size, 4));
}

std::expected<void, Error> WebGpuBuffer::upload(const std::span<const std::byte> data, const std::size_t offset) {
    const std::uint64_t start = address + offset;
    if (start % 4 == 0 && data.size() % 4 == 0) {
        std::lock_guard lock(device->mutex);
        device->forEachPage(start, data.size(), [&](const wgpu::Buffer& buffer, const std::uint64_t at, const std::uint64_t part, const std::uint64_t bytes) {
            device->queue.WriteBuffer(buffer, at, data.data() + part, bytes);
        });
        return {};
    }
    WebGpuCommandList list;
    list.device = device;
    list.upload(address + offset, data);
    std::expected<Token, Error> token = device->submit(list, {});
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Error> WebGpuBuffer::clear() {
    const std::vector<std::byte> zeros(std::min<std::size_t>(alignUp(size, 4), std::size_t{1} << 20));
    for (std::size_t offset = 0; offset < size; offset += zeros.size())
        if (std::expected<void, Error> written = upload(std::span(zeros).first(std::min<std::size_t>(zeros.size(), alignUp(size, 4) - offset)), offset); !written)
            return written;
    return {};
}

std::expected<void, Error> WebGpuBuffer::download(const std::span<std::byte> destination, const std::size_t offset) {
    const std::uint64_t start = address + offset;
    const std::uint64_t alignedStart = start & ~std::uint64_t{3};
    const std::uint64_t bytes = alignUp(start + destination.size(), 4) - alignedStart;
    return device->download(
        bytes,
        [&](const wgpu::CommandEncoder& encoder, const wgpu::Buffer& readback) {
            device->forEachPage(alignedStart, bytes, [&](const wgpu::Buffer& buffer, const std::uint64_t at, const std::uint64_t part, const std::uint64_t size) {
                encoder.CopyBufferToBuffer(buffer, at, readback, part, size);
            });
        },
        [&](const std::span<const std::byte> mapped) { std::memcpy(destination.data(), mapped.data() + (start - alignedStart), destination.size()); });
}

}
