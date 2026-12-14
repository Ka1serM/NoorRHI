#include "NoorRHI/Pipelines/RayTracing.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

#include "NoorRHI/Core/Backend.h"

namespace NoorRHI {

namespace {

using Vector = std::array<float, 3>;

float dot(const Vector& a, const Vector& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vector cross(const Vector& a, const Vector& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vector subtract(const Vector& a, const Vector& b, const float scale) {
    return {a[0] - b[0] * scale, a[1] - b[1] * scale, a[2] - b[2] * scale};
}

Vector getAnyPerpendicular(const Vector& a) {
    const Vector axis = std::abs(a[0]) < 0.9f ? Vector{1.0f, 0.0f, 0.0f} : Vector{0.0f, 1.0f, 0.0f};
    return cross(a, axis);
}

Vector normalize(const Vector& a, const Vector& fallback, float& length) {
    length = std::sqrt(dot(a, a));
    if (length > 1e-30f)
        return {a[0] / length, a[1] / length, a[2] / length};
    const float fallbackLength = std::sqrt(dot(fallback, fallback));
    return {fallback[0] / fallbackLength, fallback[1] / fallbackLength, fallback[2] / fallbackLength};
}

float4 getQuaternion(const std::array<Vector, 3>& columns) {
    const float xx = columns[0][0], yx = columns[0][1], zx = columns[0][2];
    const float xy = columns[1][0], yy = columns[1][1], zy = columns[1][2];
    const float xz = columns[2][0], yz = columns[2][1], zz = columns[2][2];
    const float trace = xx + yy + zz;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        return {(zy - yz) / s, (xz - zx) / s, (yx - xy) / s, 0.25f * s};
    }
    if (xx > yy && xx > zz) {
        const float s = std::sqrt(1.0f + xx - yy - zz) * 2.0f;
        return {0.25f * s, (xy + yx) / s, (xz + zx) / s, (zy - yz) / s};
    }
    if (yy > zz) {
        const float s = std::sqrt(1.0f + yy - xx - zz) * 2.0f;
        return {(xy + yx) / s, 0.25f * s, (yz + zy) / s, (xz - zx) / s};
    }
    const float s = std::sqrt(1.0f + zz - xx - yy) * 2.0f;
    return {(xz + zx) / s, (yz + zy) / s, 0.25f * s, (yx - xy) / s};
}

MotionKey decompose(const float4x4& transform) {
    std::array<Vector, 3> columns;
    for (std::size_t column = 0; column < 3; ++column)
        columns[column] = {transform.values[0][column], transform.values[1][column], transform.values[2][column]};
    float xx = 0.0f;
    float yy = 0.0f;
    float zz = 0.0f;
    const Vector q0 = normalize(columns[0], {1.0f, 0.0f, 0.0f}, xx);
    const float xy = dot(q0, columns[1]);
    const Vector q1 = normalize(subtract(columns[1], q0, xy), getAnyPerpendicular(q0), yy);
    const float xz = dot(q0, columns[2]);
    const float yz = dot(q1, columns[2]);
    Vector q2 = normalize(subtract(subtract(columns[2], q0, xz), q1, yz), cross(q0, q1), zz);
    if (dot(cross(q0, q1), q2) < 0.0f) {
        q2 = {-q2[0], -q2[1], -q2[2]};
        zz = -zz;
    }
    return {{xx, xy, xz, yy},
            {yz, zz, 0.0f, 0.0f},
            getQuaternion({q0, q1, q2}),
            {transform.values[0][3], transform.values[1][3], transform.values[2][3], 0.0f}};
}

float4 lerp(const float4& a, const float4& b, const float f) {
    return {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f, a.w + (b.w - a.w) * f};
}

float4 slerp(const float4& a, const float4& b, const float f) {
    const float cosine = std::min(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w, 1.0f);
    float wa = 1.0f - f;
    float wb = f;
    if (cosine < 0.9995f) {
        const float angle = std::acos(cosine);
        wa = std::sin(wa * angle) / std::sin(angle);
        wb = std::sin(wb * angle) / std::sin(angle);
    }
    const float4 blended{a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb};
    const float length = std::sqrt(blended.x * blended.x + blended.y * blended.y + blended.z * blended.z + blended.w * blended.w);
    return {blended.x / length, blended.y / length, blended.z / length, blended.w / length};
}

float4x4 compose(const float4& scale, const float4& shear, const float4& q, const float4& translation) {
    const float rotation[3][3] = {{1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y - q.z * q.w), 2.0f * (q.x * q.z + q.y * q.w)},
                                  {2.0f * (q.x * q.y + q.z * q.w), 1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z - q.x * q.w)},
                                  {2.0f * (q.x * q.z - q.y * q.w), 2.0f * (q.y * q.z + q.x * q.w), 1.0f - 2.0f * (q.x * q.x + q.y * q.y)}};
    const float upper[3][3] = {{scale.x, scale.y, scale.z}, {0.0f, scale.w, shear.x}, {0.0f, 0.0f, shear.y}};
    float4x4 result;
    for (std::size_t row = 0; row < 3; ++row)
        for (std::size_t column = 0; column < 3; ++column)
            result.values[row][column] = rotation[row][0] * upper[0][column] + rotation[row][1] * upper[1][column] + rotation[row][2] * upper[2][column];
    result.values[0][3] = translation.x;
    result.values[1][3] = translation.y;
    result.values[2][3] = translation.z;
    result.values[3][3] = 1.0f;
    return result;
}

bool usesHardware(const Device& device) {
    return device.getFeatures().hardwareRayTracing;
}

std::expected<std::vector<InstanceRecord>, Error> makeInstanceRecords(const std::span<const Instance> instances) {
    std::vector<InstanceRecord> records;
    records.reserve(instances.size());
    for (const Instance& instance : instances) {
        std::expected<InstanceRecord, Error> record = Backend::makeInstanceRecord(instance);
        if (!record)
            return std::unexpected(std::move(record.error()));
        records.push_back(*record);
    }
    return records;
}

std::expected<void, Error> checkGeometry(const std::span<const TriangleGeometry> geometry) {
    if (geometry.empty())
        return fail(ErrorCode::InvalidArgument, "a BLAS needs at least one triangle geometry");
    for (const TriangleGeometry& item : geometry) {
        if (!item.positions || !item.indices || item.triangleCount == 0)
            return fail(ErrorCode::InvalidArgument, "a BLAS geometry needs positions, indices and a triangle count");
        if (item.stride < 3 * sizeof(float) || item.stride % sizeof(float) != 0)
            return fail(ErrorCode::InvalidArgument, "the BLAS vertex stride must be a multiple of 4 bytes and hold three floats");
        if (item.keyCount != geometry.front().keyCount || item.keyCount == 0)
            return fail(ErrorCode::InvalidArgument, "the geometries of a BLAS need one key count of at least 1");
        if (item.keyCount > 1 && (item.keyStride == 0 || item.keyStride % sizeof(float) != 0))
            return fail(ErrorCode::InvalidArgument, "the BLAS key stride must be a nonzero multiple of 4 bytes");
    }
    return {};
}

}

std::vector<MotionKey> makeMotionKeys(const std::span<const float4x4> transforms) {
    std::vector<MotionKey> keys;
    keys.reserve(transforms.size());
    for (const float4x4& transform : transforms) {
        MotionKey key = decompose(transform);
        if (!keys.empty()) {
            const float4& previous = keys.back().rotation;
            if (previous.x * key.rotation.x + previous.y * key.rotation.y + previous.z * key.rotation.z + previous.w * key.rotation.w < 0.0f)
                key.rotation = {-key.rotation.x, -key.rotation.y, -key.rotation.z, -key.rotation.w};
        }
        keys.push_back(key);
    }
    return keys;
}

float4x4 interpolateMotion(const std::span<const MotionKey> keys, const float time) {
    if (keys.size() == 1)
        return compose(keys[0].scale, keys[0].shear, keys[0].rotation, keys[0].translation);
    const float position = std::clamp(time, 0.0f, 1.0f) * static_cast<float>(keys.size() - 1);
    const std::size_t segment = std::min(static_cast<std::size_t>(position), keys.size() - 2);
    const float f = position - static_cast<float>(segment);
    const MotionKey& a = keys[segment];
    const MotionKey& b = keys[segment + 1];
    return compose(lerp(a.scale, b.scale, f), lerp(a.shear, b.shear, f), slerp(a.rotation, b.rotation, f), lerp(a.translation, b.translation, f));
}

namespace Backend {

std::expected<InstanceRecord, Error> makeInstanceRecord(const Instance& instance) {
    if (!instance.blas || !*instance.blas)
        return fail(ErrorCode::InvalidArgument, "a TLAS instance needs a built BLAS");
    if (instance.customIndex > 0x00ffffffu || instance.shaderBindingTableOffset > 0x00ffffffu)
        return fail(ErrorCode::InvalidArgument, "the custom index and the shader binding table offset of an instance must fit in 24 bits");
    if (instance.motion.size() == 1)
        return fail(ErrorCode::InvalidArgument, "an instance that moves needs at least two motion keys");
    const float4x4 transform = instance.motion.empty() ? instance.transform : interpolateMotion(instance.motion, 0.0f);
    InstanceRecord record{};
    for (std::size_t row = 0; row < 3; ++row)
        for (std::size_t column = 0; column < 4; ++column)
            record.transform[row * 4 + column] = transform.values[row][column];
    record.customIndexAndMask = instance.customIndex | std::uint32_t{instance.mask} << 24;
    record.shaderBindingTableOffsetAndFlags = instance.shaderBindingTableOffset | std::uint32_t{instance.flags} << 24;
    record.blasAddress = instance.blas->getAddress();
    return record;
}

std::expected<MotionRecords, Error> makeMotionRecords(const std::span<const Instance> instances, const std::span<InstanceRecord> records) {
    MotionRecords motion;
    std::vector<uint4> keys;
    for (std::size_t index = 0; index < instances.size(); ++index) {
        const Instance& instance = instances[index];
        const AccelerationStructure& blas = *Access::get(*instance.blas);
        if (instance.motion.empty() && blas.deformTable == 0)
            continue;
        const auto record = static_cast<std::uint32_t>(motion.instances.size());
        if (record > 0x00ffffffu)
            return fail(ErrorCode::InvalidArgument, "a TLAS holds at most 2^24 instances that move or deform");
        motion.table.push_back({static_cast<std::uint32_t>(keys.size()), static_cast<std::uint32_t>(instance.motion.size()), instance.flags,
                                instance.shaderBindingTableOffset});
        motion.table.push_back({0, 0, static_cast<std::uint32_t>(blas.deformTable), static_cast<std::uint32_t>(blas.deformTable >> 32)});
        for (const MotionKey& key : instance.motion) {
            const std::array<uint4, 4> words = std::bit_cast<std::array<uint4, 4>>(key);
            keys.insert(keys.end(), words.begin(), words.end());
        }
        records[index].shaderBindingTableOffsetAndFlags = record | (records[index].shaderBindingTableOffsetAndFlags & 0xff000000u);
        motion.instances.push_back(static_cast<std::uint32_t>(index));
        motion.structures.push_back(&blas);
    }
    const auto keyBase = static_cast<std::uint32_t>(motion.table.size());
    for (std::size_t record = 0; record < motion.instances.size(); ++record)
        motion.table[record * 2].x += keyBase;
    motion.table.insert(motion.table.end(), keys.begin(), keys.end());
    return motion;
}

std::vector<uint4> makeDeformTable(const std::span<const TriangleGeometry> geometry) {
    if (geometry.front().keyCount < 2)
        return {};
    std::vector<uint4> table{{static_cast<std::uint32_t>(geometry.size()), geometry.front().keyCount, 0, 0}};
    for (const TriangleGeometry& item : geometry) {
        const std::uint64_t positions = item.positions.getAddress();
        const std::uint64_t indices = item.indices.getAddress();
        table.push_back({static_cast<std::uint32_t>(positions), static_cast<std::uint32_t>(positions >> 32), static_cast<std::uint32_t>(indices),
                         static_cast<std::uint32_t>(indices >> 32)});
        table.push_back({item.stride / static_cast<std::uint32_t>(sizeof(float)), item.keyStride / static_cast<std::uint32_t>(sizeof(float)),
                         item.opaque ? 1u : 0u, 0});
    }
    return table;
}

std::expected<void, Error> checkRefit(const std::span<const TriangleGeometry> built, const std::span<const TriangleGeometry> geometry) {
    if (built.size() != geometry.size())
        return fail(ErrorCode::InvalidArgument, "a BLAS refit needs the geometries of its build");
    for (std::size_t index = 0; index < built.size(); ++index) {
        const TriangleGeometry& before = built[index];
        const TriangleGeometry& item = geometry[index];
        if (!item.positions)
            return fail(ErrorCode::InvalidArgument, "a BLAS geometry needs positions");
        if (item.indices.getAddress() != before.indices.getAddress() || item.triangleCount != before.triangleCount || item.stride != before.stride
            || item.opaque != before.opaque || item.keyCount != before.keyCount || item.keyStride != before.keyStride)
            return fail(ErrorCode::InvalidArgument, "a BLAS refit changes only the positions of its geometries");
        if (item.keyCount > 1 && item.positions.getAddress() != before.positions.getAddress())
            return fail(ErrorCode::InvalidArgument, "a BLAS with keys refits at the positions of its build");
    }
    return {};
}

}

std::expected<void, Error> AccelerationStructure::adopt(std::expected<std::shared_ptr<Backend::AccelerationStructure>, Error> built) {
    if (!built)
        return std::unexpected(std::move(built.error()));
    address = (*built)->address;
    backend = std::move(*built);
    return {};
}

std::expected<void, Error> AccelerationStructure::build(Device& device, const std::span<const TriangleGeometry> geometry, const BuildMode mode) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (std::expected<void, Error> checked = checkGeometry(geometry); !checked)
        return checked;
    return adopt(usesHardware(device) ? Backend::buildHardwareBlas(device, geometry, mode) : Backend::buildSoftwareBlas(device, geometry, mode));
}

std::expected<void, Error> AccelerationStructure::build(Device& device, const std::span<const Instance> instances) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (instances.empty())
        return fail(ErrorCode::InvalidArgument, "a TLAS needs at least one instance");
    std::expected<std::vector<InstanceRecord>, Error> records = makeInstanceRecords(instances);
    if (!records)
        return std::unexpected(std::move(records.error()));
    std::expected<Backend::MotionRecords, Error> motion = Backend::makeMotionRecords(instances, *records);
    if (!motion)
        return std::unexpected(std::move(motion.error()));
    return adopt(usesHardware(device) ? Backend::buildHardwareTlas(device, *records, *motion) : Backend::buildSoftwareTlas(device, *records, *motion));
}

std::expected<void, Error> AccelerationStructure::build(Device& device, const Ptr<InstanceRecord> records, const std::uint32_t count) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (!records || count == 0)
        return fail(ErrorCode::InvalidArgument, "a TLAS needs instance records and at least one instance");
    return adopt(usesHardware(device) ? Backend::buildHardwareTlas(device, records, count) : Backend::buildSoftwareTlas(device, records, count));
}

std::expected<void, Error> AccelerationStructure::update(const std::span<const TriangleGeometry> geometry) {
    if (!backend)
        return fail(ErrorCode::InvalidState, "update needs a built acceleration structure");
    return backend->refit(geometry);
}

std::expected<void, Error> AccelerationStructure::update(const std::span<const Instance> instances) {
    if (!backend)
        return fail(ErrorCode::InvalidState, "update needs a built acceleration structure");
    std::expected<std::vector<InstanceRecord>, Error> records = makeInstanceRecords(instances);
    if (!records)
        return std::unexpected(std::move(records.error()));
    std::expected<Backend::MotionRecords, Error> motion = Backend::makeMotionRecords(instances, *records);
    if (!motion)
        return std::unexpected(std::move(motion.error()));
    return backend->update(*records, *motion);
}

std::expected<void, Error> AccelerationStructure::update(const Ptr<InstanceRecord> records, const std::uint32_t count) {
    if (!backend)
        return fail(ErrorCode::InvalidState, "update needs a built acceleration structure");
    if (!records)
        return fail(ErrorCode::InvalidArgument, "the TLAS instance records have no address");
    return backend->update(records, count);
}

std::expected<void, Error> RayTracingLibrary::open(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface) {
    if (std::expected<void, Error> opened = openAsync(device, desc, interface, false); !opened)
        return opened;
    if (std::expected<void, Error> compiled = backend->wait(); !compiled) {
        backend.reset();
        return compiled;
    }
    return {};
}

std::expected<void, Error> RayTracingLibrary::openAsync(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface) {
    return openAsync(device, desc, interface, true);
}

std::expected<void, Error> RayTracingLibrary::openAsync(Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface,
                                                        const bool background) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    Backend::RayTracingLibraryResult opened =
        usesHardware(device) ? Backend::openHardwareLibrary(device, desc, interface, background) : Backend::openSoftwareLibrary(device, desc, interface);
    if (!opened)
        return std::unexpected(std::move(opened.error()));
    (*opened)->interface = interface;
    backend = std::move(*opened);
    return {};
}

bool RayTracingLibrary::isReady() const {
    if (!backend)
        return false;
    backend->poll();
    return backend->ready;
}

std::expected<void, Error> RayTracingLibrary::wait() const {
    if (!backend)
        return fail(ErrorCode::InvalidState, "the ray tracing library is not open");
    return backend->wait();
}

std::expected<void, Error> RayTracingPipeline::open(Device& device, const std::span<const RayTracingLibrary> libraries,
                                                    const std::span<const std::uint32_t> hitGroups) {
    if (std::expected<void, Error> opened = openAsync(device, libraries, hitGroups, false); !opened)
        return opened;
    if (std::expected<void, Error> compiled = backend->wait(); !compiled) {
        backend.reset();
        return compiled;
    }
    return {};
}

std::expected<void, Error> RayTracingPipeline::openAsync(Device& device, const std::span<const RayTracingLibrary> libraries,
                                                         const std::span<const std::uint32_t> hitGroups) {
    return openAsync(device, libraries, hitGroups, true);
}

std::expected<void, Error> RayTracingPipeline::openAsync(Device& device, const std::span<const RayTracingLibrary> libraries,
                                                         const std::span<const std::uint32_t> hitGroups, const bool background) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (libraries.empty())
        return fail(ErrorCode::InvalidArgument, "a ray tracing pipeline needs at least one library");
    std::vector<std::shared_ptr<Backend::RayTracingLibrary>> backends;
    backends.reserve(libraries.size());
    for (const RayTracingLibrary& library : libraries) {
        if (!library)
            return fail(ErrorCode::InvalidArgument, "a ray tracing library is not open");
        if (library.backend->interface != libraries.front().backend->interface)
            return fail(ErrorCode::InvalidArgument, "linked ray tracing libraries must share one interface");
        if (std::expected<void, Error> compiled = library.backend->wait(); !compiled)
            return compiled;
        backends.push_back(library.backend);
    }
    Backend::RayTracingPipelineResult opened = usesHardware(device) ? Backend::openHardwarePipeline(device, backends, hitGroups)
                                                                    : Backend::openSoftwarePipeline(device, backends, hitGroups, background);
    if (!opened)
        return std::unexpected(std::move(opened.error()));
    backend = std::move(*opened);
    return {};
}

bool RayTracingPipeline::isReady() const {
    return backend && backend->isReady();
}

std::expected<void, Error> RayTracingPipeline::wait() const {
    if (!backend)
        return fail(ErrorCode::InvalidState, "the ray tracing pipeline is not open");
    return backend->wait();
}

std::expected<void, Error> RayTracingPipeline::open(const RayTracingPipeline& linked, const std::span<const std::uint32_t> hitGroups) {
    if (!linked)
        return fail(ErrorCode::InvalidArgument, "the linked ray tracing pipeline is not open");
    Backend::RayTracingPipelineResult opened = linked.backend->relink(hitGroups);
    if (!opened)
        return std::unexpected(std::move(opened.error()));
    backend = std::move(*opened);
    return {};
}

}
