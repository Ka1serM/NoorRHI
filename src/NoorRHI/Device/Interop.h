#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <functional>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Core/Error.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Image.h"

namespace NoorRHI::Interop {

struct DeviceHandles {
    std::uintptr_t instance = 0;
    std::uintptr_t physicalDevice = 0;
    std::uintptr_t device = 0;
    std::uintptr_t queue = 0;
    std::uint32_t queueFamily = 0;
    std::uintptr_t pipelineCache = 0;
    //! VkPhysicalDeviceIDProperties::deviceUUID, which another API compares with its own device before it imports memory.
    std::array<std::uint8_t, 16> deviceUuid{};
};

//! A file descriptor on Linux and an NT handle on Windows, of the opaque handle type; the receiver owns it and closes it.
using ExternalHandle = std::intptr_t;

struct ExternalImageMemory {
    ExternalHandle handle = -1;
    std::uint64_t allocationSize = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t format = 0;
};

//! A binary semaphore that another API imports once; each signal follows all submitted work, and the other API submits its wait before the next one.
class SharedSemaphore {
public:
    SharedSemaphore() = default;
    SharedSemaphore(const SharedSemaphore&) = delete;
    SharedSemaphore& operator=(const SharedSemaphore&) = delete;
    ~SharedSemaphore() { close(); }

    //! Returns the handle that the other API imports.
    [[nodiscard]] std::expected<ExternalHandle, Error> open(Device& device);
    [[nodiscard]] std::expected<void, Error> signal();
    //! The device destroys the semaphore after the work submitted so far.
    void close();
    explicit operator bool() const { return semaphore != 0; }

private:
    Device* device = nullptr;
    std::uintptr_t semaphore = 0;
};

[[nodiscard]] std::expected<DeviceHandles, Error> getDeviceHandles(const Device& device);
//! Writes the pipeline cache to its file now, so pipelines that a library made through DeviceHandles::pipelineCache outlive a process that does not close the device.
[[nodiscard]] std::expected<void, Error> savePipelineCache(Device& device);
[[nodiscard]] std::expected<std::uintptr_t, Error> getCommandBuffer(const CommandList& list);
[[nodiscard]] std::expected<std::uintptr_t, Error> getImage(const Image& image);
[[nodiscard]] std::expected<std::uintptr_t, Error> getImageView(const Image& image);
[[nodiscard]] std::expected<ExternalImageMemory, Error> exportImageMemory(const Image& image);
std::uint32_t getNativeFormat(ImageFormat format);
//! The device runs release once the GPU has finished the command lists opened so far, also those still recording, so a library can free what they use.
void retire(Device& device, std::function<void()> release);

}
