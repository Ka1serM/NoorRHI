#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include "CallTypes.h"
#include "CallableCaller.slang.h"
#include "CallableShaders.slang.h"
#include "HitFilter.slang.h"
#include "Motion.h"
#include "Motion.slang.h"
#include "RayGrid.slang.h"
#include "RayQuery.slang.h"
#include "RayTracing.h"
#include "RayTracing.slang.h"
#include "Test.h"

using namespace NoorRHI;

namespace {

constexpr std::uint32_t width = 16;
constexpr std::uint32_t height = 16;
constexpr std::uint32_t frontFaceHit = 2;

struct Scene {
    Buffer<float3> positions;
    Buffer<std::uint32_t> indices;
    AccelerationStructure blas;
    AccelerationStructure tlas;
    Instance instance;
};

std::expected<void, Error> openScene(Device& device, Scene& scene) {
    const std::vector<float3> vertices{{-0.6f, -0.6f, 0.0f}, {0.6f, -0.6f, 0.0f}, {0.0f, 0.6f, 0.0f}};
    const std::vector<std::uint32_t> triangle{0, 1, 2};
    for (std::expected<void, Error> step : {scene.positions.open(device, vertices.size()), scene.indices.open(device, triangle.size())})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {scene.positions.upload(vertices), scene.indices.upload(triangle)})
        if (!step)
            return step;
    const TriangleGeometry geometry{.positions = scene.positions.getPtr(), .indices = scene.indices.getPtr(), .triangleCount = 1};
    if (std::expected<void, Error> built = scene.blas.build(device, {&geometry, 1}); !built)
        return built;
    scene.instance.blas = &scene.blas;
    for (std::size_t index = 0; index < 4; ++index)
        scene.instance.transform.values[index][index] = 1.0f;
    return scene.tlas.build(device, {&scene.instance, 1});
}

std::expected<std::vector<std::uint32_t>, Error> finish(Device& device, CommandList&& list, const Buffer<std::uint32_t>& output) {
    if (std::expected<void, Error> executed = Test::execute(device, std::move(list)); !executed)
        return std::unexpected(std::move(executed.error()));
    std::vector<std::uint32_t> hits(width * height);
    if (std::expected<void, Error> downloaded = output.download(hits); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return hits;
}

std::expected<std::vector<std::uint32_t>, Error> trace(Device& device, const RayTracingPipeline& pipeline, const Buffer<std::uint32_t>& output,
                                                       const AccelerationStructure& scene) {
    CommandList list(device);
    list.traceRays(pipeline, RayTracing::rayGenMain, {width, height}, RayTracing::Arguments{output.getPtr(), scene.getHandle(), width});
    return finish(device, std::move(list), output);
}

std::ptrdiff_t countHits(const std::vector<std::uint32_t>& hits) {
    return std::count(hits.begin(), hits.end(), frontFaceHit);
}

void checkTriangle(const std::vector<std::uint32_t>& hits) {
    CHECK(hits[(height / 2) * width + width / 2] == frontFaceHit);
    CHECK(hits[0] == 0u);
    CHECK(hits[width - 1] == 0u);
    CHECK(hits[(height - 1) * width] == 0u);
    CHECK(countHits(hits) > 0);
    CHECK(countHits(hits) + std::count(hits.begin(), hits.end(), 0u) == static_cast<std::ptrdiff_t>(hits.size()));
}

}

TEST_CASE("ray tracing hits a triangle in an acceleration structure and follows instance updates") {
    static_assert(sizeof(RayTracing::Arguments) == 20 && offsetof(RayTracing::Arguments, scene) == 8);
    Device* device = Test::getDevice();
    REQUIRE(device);
    Scene scene;
    REQUIRE_OK(openScene(*device, scene));
    REQUIRE(scene.tlas.getAddress() != 0);

    const RayTracingInterface interface{.maxPayloadSize = sizeof(std::uint32_t)};
    std::array<RayTracingLibrary, 2> libraries;
    REQUIRE_OK(libraries[0].open(*device, {.raygen = {RayTracing::rayGenMain}, .miss = {RayTracing::missMain}}, interface));
    REQUIRE_OK(libraries[1].open(*device, {.closestHit = {RayTracing::closestHitMain}}, interface));
    const std::array<std::uint32_t, 1> hitGroups{0};
    RayTracingPipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, libraries, hitGroups));

    Buffer<std::uint32_t> output;
    REQUIRE_OK(output.open(*device, width * height));
    std::expected<std::vector<std::uint32_t>, Error> hits = trace(*device, pipeline, output, scene.tlas);
    REQUIRE_OK(hits);
    checkTriangle(*hits);

    scene.instance.transform.values[0][3] = 10.0f;
    REQUIRE_OK(scene.tlas.update({&scene.instance, 1}));
    hits = trace(*device, pipeline, output, scene.tlas);
    REQUIRE_OK(hits);
    CHECK(countHits(*hits) == 0);

    scene.instance.transform.values[0][3] = 0.0f;
    REQUIRE_OK(scene.tlas.update({&scene.instance, 1}));
    hits = trace(*device, pipeline, output, scene.tlas);
    REQUIRE_OK(hits);
    checkTriangle(*hits);

    RayTracingPipeline relinked;
    REQUIRE_OK(relinked.open(pipeline, hitGroups));
    hits = trace(*device, relinked, output, scene.tlas);
    REQUIRE_OK(hits);
    checkTriangle(*hits);
}

TEST_CASE("callShader runs the callable shaders of another library by pipeline index") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    const RayTracingInterface interface{.maxPayloadSize = sizeof(CallTypes::Payload)};
    std::array<RayTracingLibrary, 2> libraries;
    REQUIRE_OK(libraries[0].open(*device, {.raygen = {CallableCaller::callerMain}}, interface));
    REQUIRE_OK(libraries[1].openAsync(*device, {.callable = {CallableShaders::tripleValue, CallableShaders::squareValue}}, interface));
    REQUIRE_OK(libraries[1].wait());
    CHECK(libraries[1].isReady());
    RayTracingPipeline pipeline;
    REQUIRE_OK(pipeline.openAsync(*device, libraries, {}));
    REQUIRE_OK(pipeline.wait());
    CHECK(pipeline.isReady());

    Buffer<std::uint32_t> output;
    REQUIRE_OK(output.open(*device, width * height));
    CommandList list(*device);
    list.traceRays(pipeline, CallableCaller::callerMain, {width, height}, CallTypes::Arguments{output.getPtr(), width});
    std::expected<std::vector<std::uint32_t>, Error> values = finish(*device, std::move(list), output);
    REQUIRE_OK(values);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x)
            CHECK((*values)[y * width + x] == (x % 2 == 0 ? x * 3 + 1 + y * 100 : x * x + y * 1000));
}

TEST_CASE("inline ray queries in a compute shader hit the same triangle") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Scene scene;
    REQUIRE_OK(openScene(*device, scene));
    ComputePipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, RayQuery::rayQueryMain));
    Buffer<std::uint32_t> output;
    REQUIRE_OK(output.open(*device, width * height));
    CommandList list(*device);
    list.dispatch(pipeline, {width, height}, RayTracing::Arguments{output.getPtr(), scene.tlas.getHandle(), width});
    std::expected<std::vector<std::uint32_t>, Error> hits = finish(*device, std::move(list), output);
    REQUIRE_OK(hits);
    checkTriangle(*hits);
}

namespace {

constexpr std::uint32_t gridSize = 128;
constexpr std::uint32_t shiftedInstance = 7;

bool isCellPresent(const std::int64_t x, const std::int64_t y) {
    return x >= 0 && x < gridSize && (x + y) % 3 != 0;
}

struct Grid {
    Buffer<float3> positions;
    Buffer<std::uint32_t> indices;
    std::vector<std::uint32_t> cellPrimitives;
    AccelerationStructure blas;
    AccelerationStructure tlas;
};

std::expected<void, Error> openGrid(Device& device, Grid& grid) {
    std::vector<float3> vertices;
    std::vector<std::uint32_t> triangles;
    grid.cellPrimitives.assign(gridSize * gridSize, 0);
    const float cell = 2.0f / gridSize;
    for (std::uint32_t y = 0; y < gridSize; ++y)
        for (std::uint32_t x = 0; x < gridSize; ++x) {
            if (!isCellPresent(x, y))
                continue;
            const auto first = static_cast<std::uint32_t>(vertices.size());
            const float left = -1.0f + x * cell;
            const float bottom = -1.0f + y * cell;
            vertices.push_back({left, bottom, 0.0f});
            vertices.push_back({left + cell, bottom, 0.0f});
            vertices.push_back({left + cell, bottom + cell, 0.0f});
            vertices.push_back({left, bottom + cell, 0.0f});
            grid.cellPrimitives[y * gridSize + x] = static_cast<std::uint32_t>(triangles.size() / 3) + 1;
            triangles.insert(triangles.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
        }
    if (std::expected<void, Error> opened = grid.positions.open(device, vertices.size()); !opened)
        return opened;
    if (std::expected<void, Error> opened = grid.indices.open(device, triangles.size()); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = grid.positions.upload(vertices); !uploaded)
        return uploaded;
    if (std::expected<void, Error> uploaded = grid.indices.upload(triangles); !uploaded)
        return uploaded;
    const TriangleGeometry geometry{
        .positions = grid.positions.getPtr(), .indices = grid.indices.getPtr(), .triangleCount = static_cast<std::uint32_t>(triangles.size() / 3)};
    if (std::expected<void, Error> built = grid.blas.build(device, {&geometry, 1}); !built)
        return built;
    std::array<Instance, 2> instances{Instance{.blas = &grid.blas}, Instance{.blas = &grid.blas, .customIndex = shiftedInstance}};
    for (Instance& instance : instances)
        for (std::size_t index = 0; index < 4; ++index)
            instance.transform.values[index][index] = 1.0f;
    instances[1].transform.values[0][3] = cell;
    instances[1].transform.values[2][3] = -0.5f;
    return grid.tlas.build(device, instances);
}

std::uint32_t getExpectedGridHit(const Grid& grid, const std::uint32_t x, const std::uint32_t y) {
    if (isCellPresent(x, y))
        return grid.cellPrimitives[y * gridSize + x] + 1;
    if (isCellPresent(std::int64_t{x} - 1, y))
        return shiftedInstance << 24 | (grid.cellPrimitives[y * gridSize + x - 1] + 1);
    return 0;
}

std::expected<std::vector<std::uint32_t>, Error> downloadGrid(Device& device, CommandList&& list, const Buffer<std::uint32_t>& output) {
    if (std::expected<void, Error> executed = Test::execute(device, std::move(list)); !executed)
        return std::unexpected(std::move(executed.error()));
    std::vector<std::uint32_t> hits(gridSize * gridSize);
    if (std::expected<void, Error> downloaded = output.download(hits); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return hits;
}

std::size_t countGridMismatches(const Grid& grid, const std::vector<std::uint32_t>& hits) {
    std::size_t mismatches = 0;
    for (std::uint32_t y = 0; y < gridSize; ++y)
        for (std::uint32_t x = 0; x < gridSize; ++x)
            mismatches += hits[y * gridSize + x] != getExpectedGridHit(grid, x, y);
    return mismatches;
}

}

TEST_CASE("ray tracing finds the closest primitive and instance in a large scene") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Grid grid;
    REQUIRE_OK(openGrid(*device, grid));
    Buffer<std::uint32_t> output;
    REQUIRE_OK(output.open(*device, gridSize * gridSize));
    const RayTracing::Arguments arguments{output.getPtr(), grid.tlas.getHandle(), gridSize};

    const RayTracingInterface interface{.maxPayloadSize = sizeof(std::uint32_t)};
    std::array<RayTracingLibrary, 1> libraries;
    REQUIRE_OK(libraries[0].open(*device, {.raygen = {RayGrid::gridRayGenMain}, .miss = {RayGrid::gridMissMain}, .closestHit = {RayGrid::gridClosestHitMain}},
                                 interface));
    const std::array<std::uint32_t, 1> hitGroups{0};
    RayTracingPipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, libraries, hitGroups));
    CommandList traced(*device);
    traced.traceRays(pipeline, RayGrid::gridRayGenMain, {gridSize, gridSize}, arguments);
    std::expected<std::vector<std::uint32_t>, Error> hits = downloadGrid(*device, std::move(traced), output);
    REQUIRE_OK(hits);
    CHECK(countGridMismatches(grid, *hits) == 0);

    ComputePipeline query;
    REQUIRE_OK(query.open(*device, RayQuery::gridQueryMain));
    CommandList queried(*device);
    queried.dispatch(query, {gridSize, gridSize}, arguments);
    hits = downloadGrid(*device, std::move(queried), output);
    REQUIRE_OK(hits);
    CHECK(countGridMismatches(grid, *hits) == 0);
}

TEST_CASE("an acceleration structure without geometry is rejected") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    AccelerationStructure blas;
    CHECK(blas.build(*device, std::span<const TriangleGeometry>{}).error().code == ErrorCode::InvalidArgument);
}

namespace {

constexpr std::uint32_t rayFlagAcceptFirstHit = 0x04;
constexpr std::uint32_t rayFlagCullNonOpaque = 0x80;
constexpr std::uint32_t firstLayerHit = 0x21;
constexpr std::uint32_t secondLayerHit = 0x33;

enum FilterMode : std::uint32_t { AcceptAll, IgnoreAll, IgnoreFirstLayer, AcceptAndEnd, ObjectRay };

struct Layers {
    Buffer<float3> positions;
    Buffer<std::uint32_t> indices;
    Buffer<std::uint32_t> output;
    AccelerationStructure blas;
    AccelerationStructure tlas;
    std::array<Instance, 2> instances;
    ComputePipeline pipeline;
};

std::expected<void, Error> openLayers(Device& device, Layers& layers, const bool opaque) {
    const std::vector<float3> vertices{{-0.6f, -0.6f, 0.0f}, {0.6f, -0.6f, 0.0f}, {0.0f, 0.6f, 0.0f}};
    const std::vector<std::uint32_t> triangle{0, 1, 2};
    for (std::expected<void, Error> step : {layers.positions.open(device, vertices.size()), layers.indices.open(device, triangle.size()),
                                            layers.output.open(device, 1), layers.pipeline.open(device, HitFilter::hitFilterMain)})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {layers.positions.upload(vertices), layers.indices.upload(triangle)})
        if (!step)
            return step;
    const TriangleGeometry geometry{.positions = layers.positions.getPtr(), .indices = layers.indices.getPtr(), .triangleCount = 1, .opaque = opaque};
    if (std::expected<void, Error> built = layers.blas.build(device, {&geometry, 1}); !built)
        return built;
    layers.instances = {Instance{.blas = &layers.blas, .mask = 0x01}, Instance{.blas = &layers.blas, .customIndex = 1, .mask = 0x02}};
    for (Instance& instance : layers.instances)
        for (std::size_t index = 0; index < 4; ++index)
            instance.transform.values[index][index] = 1.0f;
    layers.instances[1].transform.values[2][3] = -0.5f;
    return layers.tlas.build(device, layers.instances);
}

std::expected<std::uint32_t, Error> filterRay(Device& device, Layers& layers, const FilterMode mode, const std::uint32_t flags = 0,
                                              const std::uint32_t mask = 0xff) {
    CommandList list(device);
    list.dispatch(layers.pipeline, {1, 1}, RayTracing::FilterArguments{layers.output.getPtr(), layers.tlas.getHandle(), mode, flags, mask});
    if (std::expected<void, Error> executed = Test::execute(device, std::move(list)); !executed)
        return std::unexpected(std::move(executed.error()));
    std::vector<std::uint32_t> value(1);
    if (std::expected<void, Error> downloaded = layers.output.download(value); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return value[0];
}

std::uint32_t getHit(const std::uint32_t value) {
    return value & 0xff;
}

std::uint32_t getCalls(const std::uint32_t value) {
    return value >> 8;
}

}

TEST_CASE("a hit filter decides which non-opaque candidates an inline ray query commits") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Layers layers;
    REQUIRE_OK(openLayers(*device, layers, false));

    std::expected<std::uint32_t, Error> value = filterRay(*device, layers, AcceptAll);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == firstLayerHit);

    value = filterRay(*device, layers, IgnoreAll);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == 0u);
    CHECK(getCalls(*value) == 2u);

    value = filterRay(*device, layers, IgnoreFirstLayer);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == secondLayerHit);

    value = filterRay(*device, layers, AcceptAndEnd);
    REQUIRE_OK(value);
    CHECK((getHit(*value) == firstLayerHit || getHit(*value) == secondLayerHit));
    CHECK(getCalls(*value) == 1u);

    value = filterRay(*device, layers, ObjectRay);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == firstLayerHit);

    value = filterRay(*device, layers, AcceptAll, 0, 0x02);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == secondLayerHit);

    value = filterRay(*device, layers, AcceptAll, rayFlagCullNonOpaque);
    REQUIRE_OK(value);
    CHECK(*value == 0u);

    value = filterRay(*device, layers, AcceptAll, rayFlagAcceptFirstHit);
    REQUIRE_OK(value);
    CHECK((getHit(*value) == firstLayerHit || getHit(*value) == secondLayerHit));
    CHECK(getCalls(*value) == 1u);
}

TEST_CASE("a hit filter is not called for opaque triangles") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Layers layers;
    REQUIRE_OK(openLayers(*device, layers, true));
    const std::expected<std::uint32_t, Error> value = filterRay(*device, layers, IgnoreAll);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == firstLayerHit);
    CHECK(getCalls(*value) == 0u);
}

TEST_CASE("a dynamic BLAS follows its triangles after an update") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Layers layers;
    REQUIRE_OK(openLayers(*device, layers, false));
    const std::vector<float3> moved{{-0.6f, -0.6f, -1.0f}, {0.6f, -0.6f, -1.0f}, {0.0f, 0.6f, -1.0f}};
    REQUIRE_OK(layers.positions.upload(moved));
    const TriangleGeometry geometry{.positions = layers.positions.getPtr(), .indices = layers.indices.getPtr(), .triangleCount = 1, .opaque = false};
    REQUIRE_OK(layers.blas.update(std::span{&geometry, 1}));
    REQUIRE_OK(layers.tlas.update(layers.instances));
    const std::expected<std::uint32_t, Error> value = filterRay(*device, layers, AcceptAll);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == 0x41u);
}

TEST_CASE("a dynamic BLAS refits at positions in another buffer") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Layers layers;
    REQUIRE_OK(openLayers(*device, layers, false));
    const std::vector<float3> moved{{-0.6f, -0.6f, -1.0f}, {0.6f, -0.6f, -1.0f}, {0.0f, 0.6f, -1.0f}};
    Buffer<float3> next;
    REQUIRE_OK(next.open(*device, moved.size()));
    REQUIRE_OK(next.upload(moved));
    const TriangleGeometry geometry{.positions = next.getPtr(), .indices = layers.indices.getPtr(), .triangleCount = 1, .opaque = false};
    REQUIRE_OK(layers.blas.update(std::span{&geometry, 1}));
    REQUIRE_OK(layers.tlas.update(layers.instances));
    const std::expected<std::uint32_t, Error> value = filterRay(*device, layers, AcceptAll);
    REQUIRE_OK(value);
    CHECK(getHit(*value) == 0x41u);
    const TriangleGeometry changed{.positions = next.getPtr(), .indices = layers.indices.getPtr(), .triangleCount = 1, .opaque = true};
    CHECK(layers.blas.update(std::span{&changed, 1}).error().code == ErrorCode::InvalidArgument);
}

namespace {

constexpr std::uint32_t motionWidth = 64;
constexpr std::uint32_t motionTimes = 9;
constexpr float motionStart = -2.0f;
constexpr float motionStep = 4.0f / motionWidth;
constexpr float motionMargin = 0.03f;

struct MotionScene {
    Buffer<float3> positions;
    Buffer<float3> keyedPositions;
    Buffer<std::uint32_t> indices;
    AccelerationStructure blas;
    AccelerationStructure deformed;
    AccelerationStructure tlas;
    std::vector<MotionKey> moving;
    std::vector<MotionKey> rotating;
    std::array<Instance, 3> instances;
};

float4x4 makeTransform(const float angle, const float x, const float y) {
    float4x4 transform;
    transform.values[0][0] = std::cos(angle);
    transform.values[0][1] = -std::sin(angle);
    transform.values[1][0] = std::sin(angle);
    transform.values[1][1] = std::cos(angle);
    transform.values[2][2] = 1.0f;
    transform.values[3][3] = 1.0f;
    transform.values[0][3] = x;
    transform.values[1][3] = y;
    return transform;
}

std::vector<float3> makeQuad(const float x, const float halfWidth, const float halfHeight) {
    return {{x - halfWidth, -halfHeight, 0.0f}, {x + halfWidth, -halfHeight, 0.0f}, {x + halfWidth, halfHeight, 0.0f}, {x - halfWidth, halfHeight, 0.0f}};
}

std::expected<void, Error> openMotionScene(Device& device, MotionScene& scene) {
    const std::vector<float3> quad = makeQuad(0.0f, 1.0f, 0.1f);
    std::vector<float3> keyed = makeQuad(-1.0f, 0.5f, 0.5f);
    const std::vector<float3> last = makeQuad(1.0f, 0.5f, 0.5f);
    keyed.insert(keyed.end(), last.begin(), last.end());
    const std::vector<std::uint32_t> triangles{0, 1, 2, 0, 2, 3};
    for (std::expected<void, Error> step : {scene.positions.open(device, quad.size()), scene.keyedPositions.open(device, keyed.size()),
                                            scene.indices.open(device, triangles.size())})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {scene.positions.upload(quad), scene.keyedPositions.upload(keyed), scene.indices.upload(triangles)})
        if (!step)
            return step;
    const TriangleGeometry geometry{.positions = scene.positions.getPtr(), .indices = scene.indices.getPtr(), .triangleCount = 2};
    if (std::expected<void, Error> built = scene.blas.build(device, {&geometry, 1}); !built)
        return built;
    const TriangleGeometry deforming{.positions = scene.keyedPositions.getPtr(),
                                     .indices = scene.indices.getPtr(),
                                     .triangleCount = 2,
                                     .keyCount = 2,
                                     .keyStride = 4 * sizeof(float3)};
    if (std::expected<void, Error> built = scene.deformed.build(device, {&deforming, 1}); !built)
        return built;
    const std::array<float4x4, 2> moving{makeTransform(0.0f, -1.0f, -2.0f), makeTransform(0.0f, 1.0f, -2.0f)};
    const std::array<float4x4, 2> rotating{makeTransform(0.0f, 0.0f, 0.0f), makeTransform(std::numbers::pi_v<float> / 2.0f, 0.0f, 0.0f)};
    scene.moving = makeMotionKeys(moving);
    scene.rotating = makeMotionKeys(rotating);
    scene.instances[0] = {.blas = &scene.blas, .customIndex = 0, .motion = scene.moving};
    scene.instances[1] = {.blas = &scene.blas, .customIndex = 1, .motion = scene.rotating};
    scene.instances[2] = {.blas = &scene.deformed, .transform = makeTransform(0.0f, 0.0f, 2.0f), .customIndex = 2};
    return scene.tlas.build(device, scene.instances);
}

//! Returns the custom index plus one of the instance that the ray at x and row y hits at time t, zero for a miss, or -1 near an edge.
int expectMotionHit(const float x, const float y, const float time) {
    const auto inside = [](const float value, const float half) { return std::abs(value) < half - motionMargin ? 1 : std::abs(value) > half + motionMargin ? 0 : -1; };
    if (y < -1.0f) {
        const int hit = inside(x - (-1.0f + 2.0f * time), 1.0f);
        return hit > 0 ? 1 : hit;
    }
    if (y > 1.0f) {
        const int hit = inside(x - (-1.0f + 2.0f * time), 0.5f);
        return hit > 0 ? 3 : hit;
    }
    const float angle = time * std::numbers::pi_v<float> / 2.0f;
    const int along = inside(x * std::cos(angle), 1.0f);
    const int across = inside(x * std::sin(angle), 0.1f);
    if (along == 0 || across == 0)
        return 0;
    return along < 0 || across < 0 ? -1 : 2;
}

}

TEST_CASE("timed ray queries see instances that move and triangles that deform") {
    static_assert(sizeof(MotionKey) == 64);
    Device* device = Test::getDevice();
    REQUIRE(device);
    MotionScene scene;
    REQUIRE_OK(openMotionScene(*device, scene));
    ComputePipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, Motion::motionQueryMain));
    Buffer<std::uint32_t> output;
    REQUIRE_OK(output.open(*device, motionWidth * motionTimes));
    for (const float y : {-2.0f, 0.0f, 2.0f}) {
        CommandList list(*device);
        list.dispatch(pipeline, {motionWidth, motionTimes},
                      Motion::Arguments{output.getPtr(), scene.tlas.getHandle(), motionStart, y, motionStep, motionWidth, motionTimes});
        REQUIRE_OK(Test::execute(*device, std::move(list)));
        std::vector<std::uint32_t> hits(motionWidth * motionTimes);
        REQUIRE_OK(output.download(hits));
        for (std::uint32_t time = 0; time < motionTimes; ++time)
            for (std::uint32_t column = 0; column < motionWidth; ++column) {
                const float x = motionStart + (static_cast<float>(column) + 0.5f) * motionStep;
                const int expected = expectMotionHit(x, y, static_cast<float>(time) / (motionTimes - 1));
                if (expected < 0)
                    continue;
                const std::uint32_t hit = hits[time * motionWidth + column];
                const std::uint32_t wanted = expected == 0 ? 0u : static_cast<std::uint32_t>(expected) | 0x100u;
                CHECK(hit == wanted);
            }
    }
}
