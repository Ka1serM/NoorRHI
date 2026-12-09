#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Test.h"
#include "Volume.h"
#include "Volume.slang.h"

using namespace NoorRHI;

namespace {

//! Empty when a step fails, which the caller's size check reports.
std::vector<float> sample(Device& device, const Image& image, const Sampler& sampler, const std::vector<float4>& points) {
    Buffer<float4> pointBuffer;
    Buffer<float> results;
    ComputePipeline pipeline;
    if (!pointBuffer.open(device, points.size()) || !results.open(device, points.size()) || !pointBuffer.upload(points)
        || !pipeline.open(device, Volume::sample))
        return {};
    CommandList list(device);
    list.dispatch(pipeline, {static_cast<std::uint32_t>(points.size())},
                  Volume::Arguments{{}, image.getSampledHandle(), sampler.getHandle(), 0, pointBuffer.getPtr(), results.getPtr(),
                                    static_cast<std::uint32_t>(points.size()), 0});
    std::vector<float> values(points.size());
    if (!Test::execute(device, std::move(list)) || !results.download(values))
        return {};
    return values;
}

}

TEST_CASE("3D images take uploads and buffer copies and filter between slices") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    if (device->getFeatures().maxVolumeSide == 0) {
        Image image;
        CHECK(image.open(*device, {.width = 4, .height = 4, .depth = 4, .format = ImageFormat::R8Unorm}).error().code == ErrorCode::Unsupported);
        return;
    }
    CHECK(device->getFeatures().maxVolumeSide >= 256);
    Image invalid;
    CHECK(invalid.open(*device, {.width = 4, .height = 4, .depth = 4, .mipLevels = 2}).error().code == ErrorCode::InvalidArgument);

    //! Slice z holds the value 40 z in every texel.
    constexpr std::uint32_t width = 3;
    constexpr std::uint32_t height = 2;
    constexpr std::uint32_t depth = 5;
    Image image;
    REQUIRE_OK(image.open(*device, {.width = width, .height = height, .depth = depth, .format = ImageFormat::R8Unorm, .usage = ImageUsage::Bindless}));
    CHECK(image.getDepth() == depth);
    CHECK(image.getByteSize() == width * height * depth);
    std::vector<std::uint8_t> texels(width * height * depth);
    for (std::uint32_t index = 0; index < texels.size(); ++index)
        texels[index] = static_cast<std::uint8_t>(40 * (index / (width * height)));
    REQUIRE_OK(image.upload(std::as_bytes(std::span(texels))));
    Sampler linear;
    REQUIRE_OK(linear.open(*device, {.filter = Filter::Linear, .addressU = AddressMode::ClampToEdge, .addressV = AddressMode::ClampToEdge,
                                     .addressW = AddressMode::ClampToEdge}));
    std::vector<float4> points;
    for (const float z : {0.5f, 1.5f, 2.25f, 3.75f})
        points.push_back({0.5f, 0.5f, z / depth, 0.0f});
    std::vector<float> values = sample(*device, image, linear, points);
    REQUIRE(values.size() == points.size());
    for (std::size_t index = 0; index < points.size(); ++index)
        CHECK(std::abs(values[index] * 255.0f - 40.0f * (points[index].z * depth - 0.5f)) < 0.75f);

    //! A copy from a buffer has rows at the copy pitch and slices of height rows.
    const std::uint32_t pitch = getCopyRowPitch(ImageFormat::R8Unorm, width);
    std::vector<std::uint8_t> padded(std::size_t{pitch} * height * depth, 0);
    for (std::uint32_t z = 0; z < depth; ++z)
        for (std::uint32_t y = 0; y < height; ++y)
            for (std::uint32_t x = 0; x < width; ++x)
                padded[(std::size_t{z} * height + y) * pitch + x] = static_cast<std::uint8_t>(10 * x + 50 * y + 5 * z);
    Buffer<std::uint32_t> staging;
    REQUIRE_OK(staging.open(*device, padded.size() / 4));
    REQUIRE_OK(staging.upload(std::span(reinterpret_cast<const std::uint32_t*>(padded.data()), padded.size() / 4)));
    CommandList copy(*device);
    copy.copy(staging, 0, image, 0);
    REQUIRE_OK(Test::execute(*device, std::move(copy)));
    Sampler nearest;
    REQUIRE_OK(nearest.open(*device, {.filter = Filter::Nearest}));
    points.clear();
    for (std::uint32_t z = 0; z < depth; ++z)
        points.push_back({2.5f / width, 1.5f / height, (z + 0.5f) / depth, 0.0f});
    values = sample(*device, image, nearest, points);
    REQUIRE(values.size() == points.size());
    for (std::uint32_t z = 0; z < depth; ++z)
        CHECK(std::lround(values[z] * 255.0f) == 20 + 50 + 5 * z);

    //! Storage writes reach the sampled view of the same image.
    constexpr std::uint32_t side = 8;
    Image target;
    REQUIRE_OK(target.open(*device, {.width = side, .height = side, .depth = side, .usage = ImageUsage::Storage | ImageUsage::Bindless}));
    ComputePipeline writer;
    REQUIRE_OK(writer.open(*device, Volume::write));
    CommandList write(*device);
    write.dispatch(writer, {side * side * side}, Volume::Arguments{target.getStorageHandle(), {}, {}, side, {}, {}, 0, 0});
    REQUIRE_OK(Test::execute(*device, std::move(write)));
    points = {{(3.5f) / side, 0.5f / side, 0.5f / side, 0.0f}, {(4.0f) / side, 0.5f / side, 0.5f / side, 0.0f}};
    values = sample(*device, target, linear, points);
    REQUIRE(values.size() == points.size());
    CHECK(std::lround(values[0] * 255.0f) == 3);
    CHECK(std::abs(values[1] * 255.0f - 3.5f) < 0.1f);
}
