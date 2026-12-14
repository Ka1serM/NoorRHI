#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "NoorRHI/Core/Error.h"
#include "NoorRHI/Core/Types.h"
#include "NoorRHI/Pipelines/Pipeline.h"

namespace NoorRHI {

class Device;
namespace Backend {
struct Access;
struct AccelerationStructure;
struct RayTracingLibrary;
struct RayTracingPipeline;
}

//! One pose of a moving instance, M = T * R * S with S upper triangular, so that keys blend into rigid motion without shear.
struct MotionKey {
    //! S xx, xy, xz, yy.
    float4 scale;
    //! S yz, zz.
    float4 shear;
    float4 rotation;
    float4 translation;
};
static_assert(sizeof(MotionKey) == 64);

//! Decomposes the affine transforms, with each rotation on the near side of the one before, so that neighbor keys blend the short way.
std::vector<MotionKey> makeMotionKeys(std::span<const float4x4> transforms);
//! Keys spread evenly over [0, 1]; neighbor keys blend scale, shear and translation linearly and rotation spherically.
float4x4 interpolateMotion(std::span<const MotionKey> keys, float time);

struct TriangleGeometry {
    Ptr<float3> positions;
    Ptr<std::uint32_t> indices;
    std::uint32_t triangleCount = 0;
    std::uint32_t stride = 3 * sizeof(float);
    bool opaque = true;
    //! Key k of vertex v is at positions + k * keyStride + v * stride; the keys spread evenly over [0, 1] and only a query with a time sees them.
    std::uint32_t keyCount = 1;
    std::uint32_t keyStride = 0;
};

enum class BuildMode : std::uint8_t { Static, Dynamic };

//! Bit-exact VkAccelerationStructureInstanceKHR.
struct InstanceRecord {
    float transform[12];
    std::uint32_t customIndexAndMask;
    std::uint32_t shaderBindingTableOffsetAndFlags;
    std::uint64_t blasAddress;
};
static_assert(sizeof(InstanceRecord) == 64);

//! Flags in the top byte of InstanceRecord::shaderBindingTableOffsetAndFlags.
inline constexpr std::uint32_t instanceNoCull = 0x1u;
inline constexpr std::uint32_t instanceCounterClockwise = 0x2u;
//! The instance skips the hit filter of a query, as opaque geometry.
inline constexpr std::uint32_t instanceForceOpaque = 0x4u;

class AccelerationStructure;

struct Instance {
    const AccelerationStructure* blas = nullptr;
    float4x4 transform;
    std::uint32_t customIndex = 0;
    std::uint32_t shaderBindingTableOffset = 0;
    std::uint8_t mask = 0xff;
    //! The instance flags above; a query that culls back faces culls them only on instances without instanceNoCull.
    std::uint8_t flags = instanceNoCull;
    //! With two or more keys the instance moves and transform is unused; only a query with a time sees an instance that moves or deforms.
    std::span<const MotionKey> motion;
};

class AccelerationStructure {
public:
    [[nodiscard]] std::expected<void, Error> build(Device& device, std::span<const TriangleGeometry> geometry, BuildMode mode = BuildMode::Dynamic);
    [[nodiscard]] std::expected<void, Error> build(Device& device, std::span<const Instance> instances);
    [[nodiscard]] std::expected<void, Error> build(Device& device, Ptr<InstanceRecord> records, std::uint32_t count);
    //! Refits a dynamic BLAS after its triangles move: the geometry of its build, whose positions may be in another buffer of the same size.
    [[nodiscard]] std::expected<void, Error> update(std::span<const TriangleGeometry> geometry);
    [[nodiscard]] std::expected<void, Error> update(std::span<const Instance> instances);
    [[nodiscard]] std::expected<void, Error> update(Ptr<InstanceRecord> records, std::uint32_t count);

    std::uint64_t getAddress() const { return address; }
    AccelerationStructureHandle getHandle() const { return AccelerationStructureHandle(address); }
    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    std::expected<void, Error> adopt(std::expected<std::shared_ptr<Backend::AccelerationStructure>, Error> built);

    std::shared_ptr<Backend::AccelerationStructure> backend;
    std::uint64_t address = 0;
};

struct RayTracingPipelineDesc {
    std::vector<Shader> raygen;
    std::vector<Shader> miss;
    std::vector<Shader> closestHit;
    std::vector<Shader> anyHit;
    std::vector<Shader> intersection;
    std::vector<Shader> callable;
    bool usePipelineCache = true;
};

struct RayTracingInterface {
    std::uint32_t maxPayloadSize = 0;
    std::uint32_t maxHitAttributeSize = 8;
    bool operator==(const RayTracingInterface&) const = default;
};

class RayTracingLibrary {
public:
    [[nodiscard]] std::expected<void, Error> open(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface);
    //! Returns once the compilation starts; the shader code must stay valid until the library is ready, and a pipeline that links it waits for it.
    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface);
    bool isReady() const;
    [[nodiscard]] std::expected<void, Error> wait() const;

    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    friend class RayTracingPipeline;

    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface,
                                                       bool background);

    std::shared_ptr<Backend::RayTracingLibrary> backend;
};

class RayTracingPipeline {
public:
    [[nodiscard]] std::expected<void, Error> open(Device& device, std::span<const RayTracingLibrary> libraries, std::span<const std::uint32_t> hitGroups);
    [[nodiscard]] std::expected<void, Error> open(const RayTracingPipeline& linked, std::span<const std::uint32_t> hitGroups);
    //! Waits for the libraries, then returns once the compilation of the software kernels starts; a hardware link is ready at once.
    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, std::span<const RayTracingLibrary> libraries, std::span<const std::uint32_t> hitGroups);
    bool isReady() const;
    [[nodiscard]] std::expected<void, Error> wait() const;

    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, std::span<const RayTracingLibrary> libraries, std::span<const std::uint32_t> hitGroups,
                                                       bool background);

    std::shared_ptr<const Backend::RayTracingPipeline> backend;
};

}
