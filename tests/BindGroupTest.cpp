#include <array>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "BindGroup.h"
#include "Bound.slang.h"
#include "BoundCompute.slang.h"
#include "Test.h"

using namespace NoorRHI;

namespace {

constexpr std::uint32_t size = 4;
constexpr std::array<float, 4> depths{0.0f, 0.2f, 0.6f, 1.0f};

struct Resources {
    Image color;
    Image ids;
    Image depth;
    Image tint;
    Sampler sampler;
    BindGroup surface;
    BindGroup lookup;
};

std::expected<void, Error> openResources(Device& device, Resources& resources) {
    if (std::expected<void, Error> opened = resources.color.open(device, {.width = 2, .height = 2}); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = Test::uploadTexels(resources.color, std::array<std::uint32_t, 4>{0x40u, 0x80u, 0xc0u, 0xffu}); !uploaded)
        return uploaded;
    if (std::expected<void, Error> opened = resources.ids.open(device, {.width = 2, .height = 2, .format = ImageFormat::R32Uint}); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = Test::uploadTexels(resources.ids, std::array<std::uint32_t, 4>{10, 20, 30, 40}); !uploaded)
        return uploaded;
    if (std::expected<void, Error> opened = resources.depth.open(device, {.width = 2, .height = 2, .format = ImageFormat::R32Float}); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = resources.depth.upload(std::as_bytes(std::span<const float>(depths))); !uploaded)
        return uploaded;
    if (std::expected<void, Error> opened = resources.tint.open(device, {.width = 1, .height = 1, .usage = ImageUsage::Bindless}); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = Test::uploadTexels(resources.tint, std::array<std::uint32_t, 1>{0x80000000u}); !uploaded)
        return uploaded;
    if (std::expected<void, Error> opened = resources.sampler.open(device, {.filter = Filter::Nearest}); !opened)
        return opened;
    if (std::expected<void, Error> opened = resources.surface.open(device, BindGroupTest::Surface{resources.color, resources.sampler}); !opened)
        return opened;
    return resources.lookup.open(device, BindGroupTest::Lookup{resources.ids, resources.depth});
}

template <class Arguments>
std::expected<std::vector<std::uint32_t>, Error> drawGroups(Device& device, Resources& resources, const Shader& fragment, const Arguments& arguments) {
    Image target;
    if (std::expected<void, Error> opened = target.open(device, {.width = size, .height = size, .usage = ImageUsage::ColorAttachment}); !opened)
        return std::unexpected(std::move(opened.error()));
    GraphicsPipeline pipeline;
    if (std::expected<void, Error> opened = pipeline.open(device, {.vertex = Bound::vertMain, .fragment = fragment, .state = {.cull = CullMode::None}});
        !opened)
        return std::unexpected(std::move(opened.error()));
    CommandList list(device);
    list.beginRender({.color = &target});
    list.setBindGroup(0, resources.surface);
    list.setBindGroup(1, resources.lookup);
    list.draw(pipeline, 3, 1, arguments);
    list.endRender();
    if (std::expected<void, Error> executed = Test::execute(device, std::move(list)); !executed)
        return std::unexpected(std::move(executed.error()));
    return Test::downloadTexels(target);
}

void checkTexels(const std::vector<std::uint32_t>& texels) {
    constexpr std::array<std::uint32_t, 4> red{0x40u, 0x80u, 0xc0u, 0xffu};
    constexpr std::array<std::uint32_t, 4> green{10, 20, 30, 40};
    constexpr std::array<std::uint32_t, 4> blue{0, 51, 153, 255};
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const std::uint32_t texel = (y % 2) * 2 + x % 2;
            const std::uint32_t expected = 0x80000000u | blue[texel] << 16 | green[texel] << 8 | red[(y / 2) * 2 + x / 2];
            REQUIRE(texels[y * size + x] == expected);
        }
}

}

TEST_CASE("draws read textures from bind groups") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Resources resources;
    REQUIRE_OK(openResources(*device, resources));
    const BindGroupTest::Arguments arguments{{static_cast<float>(size), static_cast<float>(size)}, 128.0f / 255.0f};
    std::expected<std::vector<std::uint32_t>, Error> texels = drawGroups(*device, resources, Bound::fragMain, arguments);
    REQUIRE_OK(texels);
    checkTexels(*texels);
}

TEST_CASE("draws read bind groups and bindless handles together where the device has the textures") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Resources resources;
    REQUIRE_OK(openResources(*device, resources));
    const BindGroupTest::TintArguments arguments{resources.tint.getSampledHandle(), resources.sampler.getHandle(), {static_cast<float>(size), static_cast<float>(size)}};
    std::expected<std::vector<std::uint32_t>, Error> texels = drawGroups(*device, resources, Bound::tintMain, arguments);
    if (Test::webGpu && !texels && texels.error().code == ErrorCode::Unsupported)
        return static_cast<void>(std::printf("skip: %s\n", texels.error().message.c_str()));
    REQUIRE_OK(texels);
    checkTexels(*texels);
}

TEST_CASE("dispatches read textures from bind groups") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Resources resources;
    REQUIRE_OK(openResources(*device, resources));
    Buffer<std::uint32_t> result;
    REQUIRE_OK(result.open(*device, 4));
    ComputePipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, BoundCompute::main));

    CommandList list(*device);
    list.setBindGroup(0, resources.lookup);
    list.dispatch(pipeline, {2, 2}, BindGroupTest::ComputeArguments{result.getPtr(), 2});
    REQUIRE_OK(Test::execute(*device, std::move(list)));
    std::vector<std::uint32_t> values(4);
    REQUIRE_OK(result.download(values));
    CHECK(values == (std::vector<std::uint32_t>{10, 220, 630, 1040}));
}

TEST_CASE("bind groups check their images and the pipeline checks its groups") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Resources resources;
    REQUIRE_OK(openResources(*device, resources));
    BindGroup group;
    CHECK(group.open(*device, BindGroupTest::Lookup{resources.color, resources.depth}).error().code == ErrorCode::InvalidArgument);
    CHECK(group.open(*device, BindGroupTest::Surface{resources.ids, resources.sampler}).error().code == ErrorCode::InvalidArgument);
    CHECK(group.open(*device, BindGroupTest::Surface{resources.tint, resources.sampler}).error().code == ErrorCode::InvalidArgument);
    Image unopened;
    CHECK(group.open(*device, BindGroupTest::Surface{unopened, resources.sampler}).error().code == ErrorCode::InvalidArgument);
    CHECK(!group);

    ComputePipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, BoundCompute::main));
    Buffer<std::uint32_t> result;
    REQUIRE_OK(result.open(*device, 4));
    CommandList missing(*device);
    missing.dispatch(pipeline, {2, 2}, BindGroupTest::ComputeArguments{result.getPtr(), 2});
    REQUIRE(missing.getError().has_value());
    CHECK(missing.getError()->code == ErrorCode::InvalidArgument);

    CommandList wrong(*device);
    wrong.setBindGroup(0, resources.surface);
    wrong.dispatch(pipeline, {2, 2}, BindGroupTest::ComputeArguments{result.getPtr(), 2});
    REQUIRE(wrong.getError().has_value());
    CHECK(wrong.getError()->code == ErrorCode::InvalidArgument);

    CommandList outside(*device);
    outside.setBindGroup(maxBindGroups, resources.lookup);
    REQUIRE(outside.getError().has_value());
    CHECK(outside.getError()->code == ErrorCode::InvalidArgument);
}
