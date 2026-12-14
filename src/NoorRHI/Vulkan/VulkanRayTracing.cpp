#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <string>
#include <tuple>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Pipelines/RayTracing.h"
#include "NoorRHI/Shaders/RayTracingBuild.h"
#include "NoorRHI/Vulkan/Vulkan.h"

namespace NoorRHI {

namespace {

constexpr vk::BuildAccelerationStructureFlagsKHR topLevelFlags =
    vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace | vk::BuildAccelerationStructureFlagBitsKHR::eAllowUpdate;

std::uint64_t alignUp(const std::uint64_t value, const std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::expected<vk::Pipeline, Error> createPipeline(Backend::VulkanDevice& owner, const vk::RayTracingPipelineCreateInfoKHR& info,
                                                  const vk::PipelineCache cache) {
    //! Some drivers keep ray tracing compiler work alive after creation returns, so creations must not overlap.
    std::lock_guard lock(owner.rayTracingCompileMutex);
    //! NVIDIA 595 crashes in vkCmdTraceRaysKHR when the pipeline was created with a deferred operation.
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto result = static_cast<vk::Result>(VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateRayTracingPipelinesKHR(
        *owner.device, VK_NULL_HANDLE, cache, 1, reinterpret_cast<const VkRayTracingPipelineCreateInfoKHR*>(&info), nullptr, &pipeline));
    if (result != vk::Result::eSuccess)
        return Backend::failVulkan(result, "vkCreateRayTracingPipelinesKHR");
    return vk::Pipeline(pipeline);
}

struct ShaderGroups {
    explicit ShaderGroups(const Backend::VulkanDevice& device) : device(device) {}

    const Backend::VulkanDevice& device;
    std::vector<vk::PipelineShaderStageCreateInfo> stages;
    std::vector<vk::RayTracingShaderGroupCreateInfoKHR> infos;
    std::vector<Backend::ShaderGroup> groups;
    std::vector<vk::UniqueShaderModule> modules;
    std::deque<std::string> entryPoints;
    std::deque<Backend::Specialization> specializations;
    std::map<std::tuple<const std::byte*, std::string_view, ShaderStage, std::uint32_t>, std::uint32_t> stageIndices;
    std::optional<Error> error;

    std::uint32_t addStage(const Shader& shader, const ShaderStage stage, const vk::ShaderStageFlagBits flag) {
        if (error)
            return vk::ShaderUnusedKHR;
        if (std::expected<void, Error> checked = Backend::checkShader(shader, stage); !checked) {
            error = std::move(checked.error());
            return vk::ShaderUnusedKHR;
        }
        const auto key = std::tuple(shader.getSource(), shader.entryPoint, stage, shader.specialization);
        if (const auto existing = stageIndices.find(key); existing != stageIndices.end())
            return existing->second;
        std::expected<vk::UniqueShaderModule, Error> module = Backend::createShaderModule(device, shader);
        if (!module) {
            error = std::move(module.error());
            return vk::ShaderUnusedKHR;
        }
        const auto index = static_cast<std::uint32_t>(stages.size());
        stageIndices.emplace(key, index);
        stages.emplace_back(vk::PipelineShaderStageCreateFlags{}, flag, **module, entryPoints.emplace_back(shader.entryPoint).c_str(),
                            specializations.emplace_back(shader).get());
        modules.push_back(std::move(*module));
        return index;
    }

    void addGeneral(const Shader& shader, const ShaderStage stage, const vk::ShaderStageFlagBits flag, const Backend::GroupKind kind) {
        const std::uint32_t index = addStage(shader, stage, flag);
        infos.emplace_back(vk::RayTracingShaderGroupTypeKHR::eGeneral, index, vk::ShaderUnusedKHR, vk::ShaderUnusedKHR, vk::ShaderUnusedKHR);
        groups.push_back({kind, kind == Backend::GroupKind::Raygen ? shader : Shader{}});
    }
};

ShaderGroups collectGroups(const Backend::VulkanDevice& device, const RayTracingPipelineDesc& desc) {
    ShaderGroups result{device};
    for (const Shader& shader : desc.raygen)
        result.addGeneral(shader, ShaderStage::RayGeneration, vk::ShaderStageFlagBits::eRaygenKHR, Backend::GroupKind::Raygen);
    for (const Shader& shader : desc.miss)
        result.addGeneral(shader, ShaderStage::Miss, vk::ShaderStageFlagBits::eMissKHR, Backend::GroupKind::Miss);
    const std::size_t hitCount = std::max({desc.closestHit.size(), desc.anyHit.size(), desc.intersection.size()});
    for (std::size_t index = 0; index < hitCount; ++index) {
        const bool procedural = index < desc.intersection.size();
        std::uint32_t closest = vk::ShaderUnusedKHR;
        std::uint32_t any = vk::ShaderUnusedKHR;
        std::uint32_t intersection = vk::ShaderUnusedKHR;
        if (index < desc.closestHit.size() && desc.closestHit[index])
            closest = result.addStage(desc.closestHit[index], ShaderStage::ClosestHit, vk::ShaderStageFlagBits::eClosestHitKHR);
        if (index < desc.anyHit.size() && desc.anyHit[index])
            any = result.addStage(desc.anyHit[index], ShaderStage::AnyHit, vk::ShaderStageFlagBits::eAnyHitKHR);
        if (procedural)
            intersection = result.addStage(desc.intersection[index], ShaderStage::Intersection, vk::ShaderStageFlagBits::eIntersectionKHR);
        result.infos.emplace_back(procedural ? vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup : vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                                  vk::ShaderUnusedKHR, closest, any, intersection);
        result.groups.push_back({Backend::GroupKind::Hit, Shader{}});
    }
    for (const Shader& shader : desc.callable)
        result.addGeneral(shader, ShaderStage::Callable, vk::ShaderStageFlagBits::eCallableKHR, Backend::GroupKind::Callable);
    return result;
}

std::expected<void, Error> buildShaderBindingTable(Backend::VulkanRayTracingPipeline& result, const std::span<const std::uint32_t> hitGroups) {
    Backend::VulkanDevice& owner = *result.device;
    const std::vector<Backend::ShaderGroup>& groups = result.linked->groups;
    const std::uint32_t handleSize = owner.rayTracingProperties.shaderGroupHandleSize;
    const std::uint64_t baseAlignment = std::max(owner.rayTracingProperties.shaderGroupBaseAlignment, 1u);
    const std::uint64_t stride = alignUp(alignUp(handleSize, std::max(owner.rayTracingProperties.shaderGroupHandleAlignment, 1u)), baseAlignment);

    const auto collect = [&groups](const Backend::GroupKind kind) {
        std::vector<std::size_t> indices;
        for (std::size_t index = 0; index < groups.size(); ++index)
            if (groups[index].kind == kind)
                indices.push_back(index);
        return indices;
    };
    const std::vector<std::size_t> raygenRecords = collect(Backend::GroupKind::Raygen);
    const std::vector<std::size_t> missRecords = collect(Backend::GroupKind::Miss);
    const std::vector<std::size_t> hitGroupIndices = collect(Backend::GroupKind::Hit);
    const std::vector<std::size_t> callableRecords = collect(Backend::GroupKind::Callable);
    std::vector<std::size_t> hitRecords;
    hitRecords.reserve(hitGroups.size());
    for (const std::uint32_t hitGroup : hitGroups) {
        if (hitGroup >= hitGroupIndices.size())
            return fail(ErrorCode::InvalidArgument, "the shader binding table names hit group " + std::to_string(hitGroup) + " of a pipeline with "
                                                        + std::to_string(hitGroupIndices.size()));
        hitRecords.push_back(hitGroupIndices[hitGroup]);
    }

    std::vector<std::byte> handles(groups.size() * handleSize);
    if (std::expected<void, Error> queried =
            Backend::checkVulkan(owner.device->getRayTracingShaderGroupHandlesKHR(result.linked->pipeline, 0, static_cast<std::uint32_t>(groups.size()),
                                                                                  handles.size(), handles.data()),
                                 "vkGetRayTracingShaderGroupHandlesKHR");
        !queried)
        return queried;

    const std::size_t recordCount = raygenRecords.size() + missRecords.size() + hitRecords.size() + callableRecords.size();
    std::expected<Backend::Allocation, Error> table = owner.allocate(recordCount * stride, Backend::MemoryKind::Upload, baseAlignment);
    if (!table)
        return std::unexpected(std::move(table.error()));
    result.table = *table;
    std::memset(table->mapped, 0, table->size);
    const vk::DeviceAddress base = table->address;
    std::byte* const records = table->mapped;

    std::size_t record = 0;
    const auto writeRegion = [&](const std::span<const std::size_t> indices) {
        const std::size_t first = record;
        for (const std::size_t group : indices) {
            std::memcpy(records + record * stride, handles.data() + group * handleSize, handleSize);
            if (groups[group].kind == Backend::GroupKind::Raygen)
                result.raygenRegions.emplace_back(groups[group].raygen, vk::StridedDeviceAddressRegionKHR(base + record * stride, stride, stride));
            ++record;
        }
        if (record == first)
            return vk::StridedDeviceAddressRegionKHR{};
        return vk::StridedDeviceAddressRegionKHR(base + first * stride, stride, (record - first) * stride);
    };
    writeRegion(raygenRecords);
    result.missRegion = writeRegion(missRecords);
    result.hitRegion = writeRegion(hitRecords);
    result.callableRegion = writeRegion(callableRecords);
    return {};
}

constexpr vk::DeviceSize prefixBytes = 256;
constexpr vk::DeviceSize boxBytes = 6 * sizeof(float);
//! The bytes of a deforming triangle at one key in the packed copy: its first corner and two edges as three float4.
constexpr vk::DeviceSize packedBytes = 3 * 4 * sizeof(float);
constexpr std::uint32_t buildGroupSize = 128;

std::expected<std::shared_ptr<Backend::VulkanAccelerationStructure>, Error>
createStructure(Backend::VulkanDevice& owner, const vk::AccelerationStructureTypeKHR type, const vk::BuildAccelerationStructureFlagsKHR flags,
                std::vector<vk::AccelerationStructureGeometryKHR> geometries, std::vector<std::uint32_t> primitiveCounts) {
    vk::AccelerationStructureBuildGeometryInfoKHR sizeInfo(type, flags, vk::BuildAccelerationStructureModeKHR::eBuild);
    sizeInfo.setGeometries(geometries);
    const vk::AccelerationStructureBuildSizesInfoKHR sizes =
        owner.device->getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, sizeInfo, primitiveCounts);
    const bool updatable = static_cast<bool>(flags & vk::BuildAccelerationStructureFlagBitsKHR::eAllowUpdate);
    const bool topLevel = type == vk::AccelerationStructureTypeKHR::eTopLevel;
    const vk::DeviceSize front = topLevel ? prefixBytes : 0;

    auto result = std::make_shared<Backend::VulkanAccelerationStructure>();
    result->device = owner.shared_from_this();
    result->topLevel = topLevel;
    result->updatable = updatable;
    result->flags = flags;
    result->geometries = std::move(geometries);
    result->primitiveCounts = std::move(primitiveCounts);
    std::expected<Backend::Allocation, Error> storage =
        //! Acceleration structure storage offsets must be multiples of 256 bytes.
        owner.allocate(front + sizes.accelerationStructureSize, Backend::MemoryKind::Device, 256);
    if (!storage)
        return std::unexpected(std::move(storage.error()));
    result->storage = *storage;
    std::expected<vk::AccelerationStructureKHR, Error> structure = Backend::checkVulkan(
        owner.device->createAccelerationStructureKHR({{}, storage->buffer, storage->offset + front, sizes.accelerationStructureSize, type}),
        "vkCreateAccelerationStructureKHR");
    if (!structure)
        return std::unexpected(std::move(structure.error()));
    result->structure = *structure;
    std::expected<Backend::Allocation, Error> scratch =
        owner.allocate(updatable ? std::max(sizes.buildScratchSize, sizes.updateScratchSize) : sizes.buildScratchSize, Backend::MemoryKind::Device,
                       owner.accelerationProperties.minAccelerationStructureScratchOffsetAlignment);
    if (!scratch)
        return std::unexpected(std::move(scratch.error()));
    result->scratch = *scratch;
    result->address = owner.device->getAccelerationStructureAddressKHR({result->structure});
    if (topLevel)
        result->prefix = storage->address + front - 16;
    return result;
}

vk::AccelerationStructureGeometryKHR getInstanceGeometry(const vk::DeviceAddress records) {
    return {vk::GeometryTypeKHR::eInstances, vk::AccelerationStructureGeometryInstancesDataKHR(vk::False, records)};
}

vk::AccelerationStructureGeometryKHR getBoxGeometry(const vk::DeviceAddress boxes) {
    return {vk::GeometryTypeKHR::eAabbs, vk::AccelerationStructureGeometryAabbsDataKHR(boxes, boxBytes),
            vk::GeometryFlagBitsKHR::eNoDuplicateAnyHitInvocation};
}

Backend::VulkanDevice& getVulkanDevice(Device& device) {
    return static_cast<Backend::VulkanDevice&>(*Backend::Access::get(device));
}

std::expected<void, Error> reserve(Backend::VulkanDevice& owner, Backend::Allocation& target, const std::size_t bytes) {
    if (target.size >= bytes)
        return {};
    owner.retire([device = &owner, old = target] { device->release(old); });
    target = {};
    std::expected<Backend::Allocation, Error> allocated = owner.allocate(bytes, Backend::MemoryKind::Device, 16);
    if (!allocated)
        return std::unexpected(std::move(allocated.error()));
    target = *allocated;
    return {};
}

template <class Arguments>
void dispatch(Backend::VulkanCommandList& list, const ComputePipeline& kernel, const std::uint32_t threads, const Arguments& arguments) {
    list.dispatch(*Backend::Access::get(kernel), {(threads + buildGroupSize - 1) / buildGroupSize, 1, 1}, std::as_bytes(std::span(&arguments, 1)));
}

void writePrefix(Backend::VulkanCommandList& list, const std::uint64_t prefix, const std::uint64_t table) {
    const std::array<std::uint64_t, 2> words{table, 0};
    list.upload(prefix, std::as_bytes(std::span(words)));
}

bool place(Backend::VulkanCommandList& list, const std::span<const std::byte> bytes, std::uint64_t& address) {
    std::expected<Backend::Placement, Error> placed = list.place(bytes);
    if (!placed)
        return list.check(false, placed.error().code, placed.error().message);
    address = placed->address;
    return true;
}

}

namespace Backend {

VulkanAccelerationStructure::~VulkanAccelerationStructure() {
    if (!device)
        return;
    device->retire([owner = device.get(), structure = this->structure,
                    memory = std::array{storage, scratch, boundsMemory, boxes, deformMemory, packed, motionTable, motionRecords, unitBoxData}] {
        owner->device->destroyAccelerationStructureKHR(structure);
        for (const Allocation& allocation : memory)
            owner->release(allocation);
    });
}

void VulkanAccelerationStructure::record(VulkanCommandList& list, const vk::BuildAccelerationStructureModeKHR mode) {
    vk::AccelerationStructureBuildGeometryInfoKHR info(
        topLevel ? vk::AccelerationStructureTypeKHR::eTopLevel : vk::AccelerationStructureTypeKHR::eBottomLevel, flags, mode);
    info.setSrcAccelerationStructure(mode == vk::BuildAccelerationStructureModeKHR::eUpdate ? structure : vk::AccelerationStructureKHR{})
        .setDstAccelerationStructure(structure)
        .setGeometries(geometries)
        .setScratchData(scratch.address);
    std::vector<vk::AccelerationStructureBuildRangeInfoKHR> ranges;
    ranges.reserve(primitiveCounts.size());
    for (const std::uint32_t count : primitiveCounts)
        ranges.emplace_back(count, 0, 0, 0);
    const vk::AccelerationStructureBuildRangeInfoKHR* const rangePointer = ranges.data();
    list.synchronize(vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR);
    list.pool.commands.buildAccelerationStructuresKHR(info, rangePointer);
}

//! Every BLAS keeps its bounds, which a TLAS sweeps along the motion of an instance; a deforming BLAS also boxes each triangle over all keys.
void VulkanAccelerationStructure::recordBoxes(VulkanCommandList& list) const {
    const AtomicPtr<std::uint32_t> target(boundsMemory.address);
    dispatch(list, kernels->resetMotionBounds, 1, RayTracingBuild::MotionBoxArguments{{}, {}, {}, target, 0, 0, 0, 0, {}});
    std::uint64_t first = 0;
    for (const TriangleGeometry& item : sources) {
        const Ptr<float> itemBoxes = boxes.address != 0 ? Ptr<float>(boxes.address + first * boxBytes) : Ptr<float>{};
        const Ptr<float4> itemPacked = packed.address != 0 ? Ptr<float4>(packed.address + first * item.keyCount * packedBytes) : Ptr<float4>{};
        dispatch(list, kernels->gatherMotionBoxes, item.triangleCount,
                 RayTracingBuild::MotionBoxArguments{item.positions.as<float>(), item.indices, itemBoxes, target,
                                                     item.stride / static_cast<std::uint32_t>(sizeof(float)),
                                                     item.keyStride / static_cast<std::uint32_t>(sizeof(float)), item.keyCount, item.triangleCount, itemPacked});
        first += item.triangleCount;
    }
}

std::expected<void, Error> VulkanAccelerationStructure::buildBottom(const vk::BuildAccelerationStructureModeKHR mode, const std::span<const uint4> deformWords) {
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        if (!deformWords.empty())
            list.upload(deformMemory.address, std::as_bytes(deformWords));
        recordBoxes(list);
        record(list, mode);
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Error> VulkanAccelerationStructure::buildTop(const vk::BuildAccelerationStructureModeKHR mode, const std::uint64_t records) {
    geometries.front().geometry.instances.data.deviceAddress = records;
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        writePrefix(list, prefix, 0);
        record(list, mode);
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Error> VulkanAccelerationStructure::openUnitBox() {
    if (unitBox)
        return {};
    std::expected<Allocation, Error> data = device->allocate(boxBytes, MemoryKind::Device, 16);
    if (!data)
        return std::unexpected(std::move(data.error()));
    unitBoxData = *data;
    std::expected<std::shared_ptr<VulkanAccelerationStructure>, Error> box =
        createStructure(*device, vk::AccelerationStructureTypeKHR::eBottomLevel, vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
                        {getBoxGeometry(unitBoxData.address)}, {1});
    if (!box)
        return std::unexpected(std::move(box.error()));
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        const std::array<float, 6> unit{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        list.upload(unitBoxData.address, std::as_bytes(std::span(unit)));
        (*box)->record(list, vk::BuildAccelerationStructureModeKHR::eBuild);
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    unitBox = std::move(*box);
    return {};
}

//! An instance that moves becomes the unit box, which a kernel scales onto its swept bounds, and a query traces the one-instance TLAS of its BLAS inside.
std::expected<void, Error> VulkanAccelerationStructure::buildTop(const vk::BuildAccelerationStructureModeKHR mode, const std::span<const InstanceRecord> source,
                                                                 const MotionRecords& motion) {
    if (motion.instances.empty()) {
        movingScenes.clear();
        std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
            std::uint64_t records = 0;
            if (!place(list, std::as_bytes(source), records))
                return;
            geometries.front().geometry.instances.data.deviceAddress = records;
            writePrefix(list, prefix, 0);
            record(list, mode);
        });
        if (!token)
            return std::unexpected(std::move(token.error()));
        return {};
    }
    if (std::expected<void, Error> opened = openUnitBox(); !opened)
        return opened;
    std::vector<InstanceRecord> records(source.begin(), source.end());
    std::vector<uint4> table = motion.table;
    std::vector<uint4> entries;
    std::vector<std::pair<VulkanAccelerationStructure*, InstanceRecord>> scenes;
    std::map<std::pair<std::uint64_t, std::uint32_t>, std::shared_ptr<VulkanAccelerationStructure>> previous = std::move(movingScenes);
    movingScenes.clear();
    for (std::uint32_t index = 0; index < motion.instances.size(); ++index) {
        const uint4& info = table[index * 2];
        if (info.y == 0)
            continue;
        const auto& blas = static_cast<const VulkanAccelerationStructure&>(*motion.structures[index]);
        const std::pair key{blas.address, info.z};
        auto found = movingScenes.find(key);
        if (found == movingScenes.end()) {
            std::shared_ptr<VulkanAccelerationStructure> scene;
            if (const auto kept = previous.find(key); kept != previous.end()) {
                scene = kept->second;
            } else {
                std::expected<std::shared_ptr<VulkanAccelerationStructure>, Error> created =
                    createStructure(*device, vk::AccelerationStructureTypeKHR::eTopLevel, vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
                                    {getInstanceGeometry(0)}, {1});
                if (!created)
                    return std::unexpected(std::move(created.error()));
                scene = std::move(*created);
            }
            InstanceRecord inner{{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}, 0xffu << 24, info.z << 24, blas.address};
            scenes.emplace_back(scene.get(), inner);
            found = movingScenes.emplace(key, std::move(scene)).first;
        }
        table[index * 2 + 1].x = static_cast<std::uint32_t>(found->second->address);
        table[index * 2 + 1].y = static_cast<std::uint32_t>(found->second->address >> 32);
        entries.push_back({motion.instances[index], index, static_cast<std::uint32_t>(blas.bounds), static_cast<std::uint32_t>(blas.bounds >> 32)});
        InstanceRecord& wrapper = records[motion.instances[index]];
        wrapper.blasAddress = unitBox->address;
        wrapper.shaderBindingTableOffsetAndFlags = (wrapper.shaderBindingTableOffsetAndFlags & 0xff000000u) | index;
    }
    if (std::expected<void, Error> reserved = reserve(*device, motionTable, table.size() * sizeof(uint4)); !reserved)
        return reserved;
    if (std::expected<void, Error> reserved = reserve(*device, motionRecords, records.size() * sizeof(InstanceRecord)); !reserved)
        return reserved;
    std::expected<Token, Error> token = device->execute([&](VulkanCommandList& list) {
        for (auto& [scene, inner] : scenes) {
            std::uint64_t address = 0;
            if (!place(list, std::as_bytes(std::span(&inner, 1)), address))
                return;
            scene->geometries.front().geometry.instances.data.deviceAddress = address;
            scene->record(list, vk::BuildAccelerationStructureModeKHR::eBuild);
        }
        list.upload(motionTable.address, std::as_bytes(std::span(table)));
        list.upload(motionRecords.address, std::as_bytes(std::span(records)));
        if (!entries.empty()) {
            std::uint64_t entryAddress = 0;
            if (!place(list, std::as_bytes(std::span(entries)), entryAddress))
                return;
            dispatch(list, kernels->placeMotionInstances, static_cast<std::uint32_t>(entries.size()),
                     RayTracingBuild::MotionInstanceArguments{Ptr<uint4>(motionRecords.address), Ptr<uint4>(motionTable.address), Ptr<uint4>(entryAddress),
                                                              static_cast<std::uint32_t>(entries.size()), 0});
        }
        geometries.front().geometry.instances.data.deviceAddress = motionRecords.address;
        writePrefix(list, prefix, motionTable.address);
        record(list, mode);
    });
    if (!token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Error> Backend::VulkanAccelerationStructure::refit(const std::span<const TriangleGeometry> geometry) {
    if (topLevel || !updatable)
        return fail(ErrorCode::InvalidState, "refit needs a BLAS built with BuildMode::Dynamic");
    if (std::expected<void, Error> checked = checkRefit(sources, geometry); !checked)
        return checked;
    for (const TriangleGeometry& item : geometry)
        if (!device->findBuffer(item.positions.getAddress()))
            return fail(ErrorCode::InvalidArgument, "the refit positions must be inside a buffer of this device");
    for (std::size_t index = 0; index < geometry.size(); ++index) {
        sources[index].positions = geometry[index].positions;
        //! An update keeps the maxVertex of the build, which bounds the vertices by the memory after the positions of the build.
        if (geometries[index].geometryType == vk::GeometryTypeKHR::eTriangles)
            geometries[index].geometry.triangles.vertexData = geometry[index].positions.getAddress();
    }
    return buildBottom(vk::BuildAccelerationStructureModeKHR::eUpdate, {});
}

std::expected<void, Error> Backend::VulkanAccelerationStructure::update(const std::span<const InstanceRecord> records, const MotionRecords& motion) {
    if (!topLevel)
        return fail(ErrorCode::InvalidState, "update needs a TLAS");
    if (records.size() != primitiveCounts.front())
        return fail(ErrorCode::InvalidArgument, "a TLAS update cannot change the instance count");
    return buildTop(vk::BuildAccelerationStructureModeKHR::eUpdate, records, motion);
}

std::expected<void, Error> Backend::VulkanAccelerationStructure::update(const Ptr<InstanceRecord> records, const std::uint32_t count) {
    if (!topLevel)
        return fail(ErrorCode::InvalidState, "update needs a TLAS");
    if (count != primitiveCounts.front())
        return fail(ErrorCode::InvalidArgument, "a TLAS update cannot change the instance count");
    return buildTop(vk::BuildAccelerationStructureModeKHR::eUpdate, records.getAddress());
}

VulkanRayTracingLibrary::~VulkanRayTracingLibrary() {
    if (!device)
        return;
    static_cast<void>(state.wait());
    if (!pipeline)
        return;
    device->retire([owner = device.get(), pipeline = this->pipeline] { owner->device->destroyPipeline(pipeline); });
}

LinkedPipeline::~LinkedPipeline() {
    if (!device)
        return;
    device->retire([owner = device.get(), pipeline = this->pipeline] { owner->device->destroyPipeline(pipeline); });
}

VulkanRayTracingPipeline::~VulkanRayTracingPipeline() {
    if (!device)
        return;
    device->retire([owner = device.get(), table = this->table] { owner->release(table); });
}

void VulkanRayTracingPipeline::traceRays(CommandList& list, const Shader& raygen, const DispatchSize size, const std::span<const std::byte> arguments) const {
    static_cast<VulkanCommandList&>(list).traceRays(*this, raygen, size, arguments);
}

RayTracingPipelineResult VulkanRayTracingPipeline::relink(const std::span<const std::uint32_t> hitGroups) const {
    auto result = std::make_shared<VulkanRayTracingPipeline>();
    result->device = device;
    result->linked = linked;
    if (std::expected<void, Error> built = buildShaderBindingTable(*result, hitGroups); !built)
        return std::unexpected(std::move(built.error()));
    return result;
}

AccelerationStructureResult buildHardwareBlas(NoorRHI::Device& device, const std::span<const TriangleGeometry> geometry, const BuildMode mode) {
    VulkanDevice& owner = getVulkanDevice(device);
    std::expected<std::shared_ptr<const SoftwareBuildKernels>, Error> kernels = getBuildKernels(device);
    if (!kernels)
        return std::unexpected(std::move(kernels.error()));
    std::vector<uint4> deformWords = makeDeformTable(geometry);
    Allocation boxes;
    Allocation packed;
    if (!deformWords.empty()) {
        std::uint64_t triangles = 0;
        for (std::size_t index = 0; index < geometry.size(); ++index) {
            deformWords[2 + index * 2].w = static_cast<std::uint32_t>(triangles);
            triangles += geometry[index].triangleCount;
        }
        std::expected<Allocation, Error> allocated = owner.allocate(triangles * boxBytes, MemoryKind::Device, 16);
        if (!allocated)
            return std::unexpected(std::move(allocated.error()));
        boxes = *allocated;
        allocated = owner.allocate(triangles * geometry.front().keyCount * packedBytes, MemoryKind::Device, 16);
        if (!allocated) {
            owner.release(boxes);
            return std::unexpected(std::move(allocated.error()));
        }
        packed = *allocated;
        deformWords[0].z = static_cast<std::uint32_t>(packed.address);
        deformWords[0].w = static_cast<std::uint32_t>(packed.address >> 32);
    }
    std::vector<vk::AccelerationStructureGeometryKHR> geometries;
    std::vector<std::uint32_t> primitiveCounts;
    geometries.reserve(geometry.size());
    primitiveCounts.reserve(geometry.size());
    std::uint64_t first = 0;
    for (const TriangleGeometry& item : geometry) {
        primitiveCounts.push_back(item.triangleCount);
        if (boxes.address != 0) {
            geometries.push_back(getBoxGeometry(boxes.address + first * boxBytes));
            first += item.triangleCount;
            continue;
        }
        const std::optional<BufferRange> positions = owner.findBuffer(item.positions.getAddress());
        if (!positions || positions->size < item.stride) {
            owner.release(boxes);
            return fail(ErrorCode::InvalidArgument, "the BLAS positions must be inside a buffer of this device and hold at least one vertex");
        }
        const std::uint64_t vertexCount = std::min<std::uint64_t>(positions->size / item.stride, std::numeric_limits<std::uint32_t>::max());
        const vk::AccelerationStructureGeometryTrianglesDataKHR triangles(vk::Format::eR32G32B32Sfloat, item.positions.getAddress(), item.stride,
                                                                          static_cast<std::uint32_t>(vertexCount - 1), vk::IndexType::eUint32,
                                                                          item.indices.getAddress());
        geometries.emplace_back(vk::GeometryTypeKHR::eTriangles, triangles,
                                item.opaque ? vk::GeometryFlagBitsKHR::eOpaque : vk::GeometryFlagsKHR{});
    }

    const vk::BuildAccelerationStructureFlagsKHR flags =
        mode == BuildMode::Dynamic ? vk::BuildAccelerationStructureFlagBitsKHR::eAllowUpdate | vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild
                                   : vk::BuildAccelerationStructureFlagsKHR(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace);
    std::expected<std::shared_ptr<VulkanAccelerationStructure>, Error> result =
        createStructure(owner, vk::AccelerationStructureTypeKHR::eBottomLevel, flags, std::move(geometries), std::move(primitiveCounts));
    if (!result) {
        owner.release(boxes);
        owner.release(packed);
        return std::unexpected(std::move(result.error()));
    }
    VulkanAccelerationStructure& structure = **result;
    structure.kernels = std::move(*kernels);
    structure.sources.assign(geometry.begin(), geometry.end());
    structure.boxes = boxes;
    structure.packed = packed;
    std::expected<Allocation, Error> bounds = owner.allocate(8 * sizeof(std::uint32_t), MemoryKind::Device, 16);
    if (!bounds)
        return std::unexpected(std::move(bounds.error()));
    structure.boundsMemory = *bounds;
    structure.bounds = bounds->address;
    if (!deformWords.empty()) {
        std::expected<Allocation, Error> deform = owner.allocate(deformWords.size() * sizeof(uint4), MemoryKind::Device, 16);
        if (!deform)
            return std::unexpected(std::move(deform.error()));
        structure.deformMemory = *deform;
        structure.deformTable = deform->address;
    }
    if (std::expected<void, Error> built = structure.buildBottom(vk::BuildAccelerationStructureModeKHR::eBuild, deformWords); !built)
        return std::unexpected(std::move(built.error()));
    if (!structure.updatable) {
        owner.retire([device = &owner, scratch = structure.scratch] { device->release(scratch); });
        structure.scratch = {};
    }
    return std::move(*result);
}

AccelerationStructureResult buildHardwareTlas(NoorRHI::Device& device, const std::span<const InstanceRecord> records, const MotionRecords& motion) {
    std::expected<std::shared_ptr<const SoftwareBuildKernels>, Error> kernels = getBuildKernels(device);
    if (!kernels)
        return std::unexpected(std::move(kernels.error()));
    std::expected<std::shared_ptr<VulkanAccelerationStructure>, Error> result =
        createStructure(getVulkanDevice(device), vk::AccelerationStructureTypeKHR::eTopLevel, topLevelFlags, {getInstanceGeometry(0)},
                        {static_cast<std::uint32_t>(records.size())});
    if (!result)
        return std::unexpected(std::move(result.error()));
    (*result)->kernels = std::move(*kernels);
    if (std::expected<void, Error> built = (*result)->buildTop(vk::BuildAccelerationStructureModeKHR::eBuild, records, motion); !built)
        return std::unexpected(std::move(built.error()));
    return std::move(*result);
}

AccelerationStructureResult buildHardwareTlas(NoorRHI::Device& device, const Ptr<InstanceRecord> records, const std::uint32_t count) {
    std::expected<std::shared_ptr<VulkanAccelerationStructure>, Error> result = createStructure(
        getVulkanDevice(device), vk::AccelerationStructureTypeKHR::eTopLevel, topLevelFlags, {getInstanceGeometry(records.getAddress())}, {count});
    if (!result)
        return std::unexpected(std::move(result.error()));
    if (std::expected<void, Error> built = (*result)->buildTop(vk::BuildAccelerationStructureModeKHR::eBuild, records.getAddress()); !built)
        return std::unexpected(std::move(built.error()));
    return std::move(*result);
}

//! The groups of a library are set before its compilation finishes, so a pipeline reads them after wait.
std::expected<void, Error> compileLibrary(Backend::VulkanRayTracingLibrary& result, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface) {
    Backend::VulkanDevice& owner = *result.device;
    ShaderGroups groups = collectGroups(owner, desc);
    if (groups.error)
        return std::unexpected(std::move(*groups.error));
    if (groups.groups.empty())
        return fail(ErrorCode::InvalidArgument, "a ray tracing library needs at least one shader group");

    const vk::RayTracingPipelineInterfaceCreateInfoKHR libraryInterface(interface.maxPayloadSize, interface.maxHitAttributeSize);
    vk::RayTracingPipelineCreateInfoKHR info;
    info.setFlags(vk::PipelineCreateFlagBits::eLibraryKHR)
        .setStages(groups.stages)
        .setGroups(groups.infos)
        .setMaxPipelineRayRecursionDepth(1)
        .setPLibraryInterface(&libraryInterface)
        .setLayout(*owner.pipelineLayout);
    std::expected<vk::Pipeline, Error> pipeline = createPipeline(owner, info, owner.getPipelineCache(desc.usePipelineCache));
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    result.pipeline = *pipeline;
    result.groups = std::move(groups.groups);
    if (desc.usePipelineCache && owner.pipelineCache)
        return owner.pipelineCache->save();
    return {};
}

RayTracingLibraryResult openHardwareLibrary(NoorRHI::Device& device, const RayTracingPipelineDesc& desc, const RayTracingInterface& interface,
                                            const bool background) {
    VulkanDevice& owner = getVulkanDevice(device);
    auto result = std::make_shared<VulkanRayTracingLibrary>();
    result->device = owner.shared_from_this();
    result->interface = interface;
    result->usePipelineCache = desc.usePipelineCache;
    auto job = [&library = *result, desc, interface] { library.state.finish(library, compileLibrary(library, desc, interface)); };
    if (!background) {
        job();
        return result;
    }
    owner.compile(std::move(job));
    return result;
}

RayTracingPipelineResult openHardwarePipeline(NoorRHI::Device& device, const std::span<const std::shared_ptr<RayTracingLibrary>> libraries,
                                              const std::span<const std::uint32_t> hitGroups) {
    VulkanDevice& owner = getVulkanDevice(device);
    auto linked = std::make_shared<LinkedPipeline>();
    std::vector<vk::Pipeline> handles;
    bool usePipelineCache = true;
    for (const std::shared_ptr<RayTracingLibrary>& library : libraries) {
        auto vulkan = std::static_pointer_cast<VulkanRayTracingLibrary>(library);
        handles.push_back(vulkan->pipeline);
        linked->groups.insert(linked->groups.end(), vulkan->groups.begin(), vulkan->groups.end());
        usePipelineCache = usePipelineCache && vulkan->usePipelineCache;
        linked->libraries.push_back(std::move(vulkan));
    }
    if (std::ranges::none_of(linked->groups, [](const ShaderGroup& group) { return group.kind == GroupKind::Raygen; }))
        return fail(ErrorCode::InvalidArgument, "a ray tracing pipeline needs a ray generation shader");

    const RayTracingInterface& interface = linked->libraries.front()->interface;
    const vk::RayTracingPipelineInterfaceCreateInfoKHR libraryInterface(interface.maxPayloadSize, interface.maxHitAttributeSize);
    const vk::PipelineLibraryCreateInfoKHR libraryInfo(handles);
    vk::RayTracingPipelineCreateInfoKHR info;
    info.setMaxPipelineRayRecursionDepth(1).setPLibraryInfo(&libraryInfo).setPLibraryInterface(&libraryInterface).setLayout(*owner.pipelineLayout);
    std::expected<vk::Pipeline, Error> pipeline = createPipeline(owner, info, owner.getPipelineCache(usePipelineCache));
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    linked->device = owner.shared_from_this();
    linked->pipeline = *pipeline;

    auto result = std::make_shared<VulkanRayTracingPipeline>();
    result->device = linked->device;
    result->linked = std::move(linked);
    if (std::expected<void, Error> built = buildShaderBindingTable(*result, hitGroups); !built)
        return std::unexpected(std::move(built.error()));
    return result;
}

}

}
