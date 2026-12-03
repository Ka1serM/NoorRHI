#include <array>
#include <cstdint>
#include <vector>

#include "Test.h"

using namespace NoorRHI;

namespace {

std::vector<std::uint32_t> makePattern(const std::uint32_t width, const std::uint32_t height, const std::uint32_t seed) {
    std::vector<std::uint32_t> texels(std::size_t{width} * height);
    for (std::uint32_t index = 0; index < texels.size(); ++index)
        texels[index] = (index * 2654435761u) ^ seed;
    return texels;
}

}

TEST_CASE("images round trip and download regions") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    constexpr std::uint32_t width = 37;
    constexpr std::uint32_t height = 21;
    Image image;
    REQUIRE_OK(image.open(*device, {.width = width, .height = height}));
    const std::vector<std::uint32_t> texels = makePattern(width, height, 7);
    REQUIRE_OK(Test::uploadTexels(image, texels));
    std::expected<std::vector<std::uint32_t>, Error> downloaded = Test::downloadTexels(image);
    REQUIRE_OK(downloaded);
    CHECK(*downloaded == texels);

    std::vector<std::uint32_t> region(5 * 3);
    REQUIRE_OK(image.download(std::as_writable_bytes(std::span(region)), {4, 6, 5, 3}));
    for (std::uint32_t y = 0; y < 3; ++y)
        for (std::uint32_t x = 0; x < 5; ++x)
            REQUIRE(region[y * 5 + x] == texels[(y + 6) * width + x + 4]);
}

TEST_CASE("many sampled images of distinct sizes live side by side") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    std::vector<Image> images(48);
    for (std::uint32_t index = 0; index < images.size(); ++index) {
        const std::uint32_t width = 3 + index * 7;
        const std::uint32_t height = 5 + index * 3;
        REQUIRE_OK(images[index].open(*device, {.width = width, .height = height}));
        REQUIRE_OK(Test::uploadTexels(images[index], makePattern(width, height, index)));
    }
    for (std::uint32_t index = 0; index < images.size(); index += 5)
        images[index] = {};
    for (std::uint32_t index = 0; index < images.size(); ++index) {
        if (!images[index])
            continue;
        std::expected<std::vector<std::uint32_t>, Error> texels = Test::downloadTexels(images[index]);
        REQUIRE_OK(texels);
        REQUIRE(*texels == makePattern(images[index].getWidth(), images[index].getHeight(), index));
    }
}

TEST_CASE("mip chains upload as one block") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Image image;
    REQUIRE_OK(image.open(*device, {.width = 64, .height = 32, .mipLevels = 7}));
    std::vector<std::uint32_t> chain(image.getByteSize() / 4);
    for (std::uint32_t index = 0; index < chain.size(); ++index)
        chain[index] = index;
    REQUIRE_OK(Test::uploadTexels(image, chain));
    std::expected<std::vector<std::uint32_t>, Error> level = Test::downloadTexels(image);
    REQUIRE_OK(level);
    CHECK(std::equal(level->begin(), level->end(), chain.begin()));
}

TEST_CASE("a list uploads levels in its order") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    constexpr std::uint32_t width = 37;
    constexpr std::uint32_t height = 21;
    Image image;
    Image copied;
    REQUIRE_OK(image.open(*device, {.width = width, .height = height, .mipLevels = 2}));
    REQUIRE_OK(copied.open(*device, {.width = width, .height = height}));
    const std::vector<std::uint32_t> base = makePattern(width, height, 3);
    const std::vector<std::uint32_t> second = makePattern(width / 2, height / 2, 5);
    const std::vector<std::uint32_t> later = makePattern(width, height, 9);

    CommandList list(*device);
    list.upload(image, 0, std::as_bytes(std::span(base)));
    list.upload(image, 1, std::as_bytes(std::span(second)));
    list.copy(image, copied);
    list.upload(image, 0, std::as_bytes(std::span(later)));
    REQUIRE_OK(Test::execute(*device, std::move(list)));
    std::expected<std::vector<std::uint32_t>, Error> first = Test::downloadTexels(copied);
    REQUIRE_OK(first);
    CHECK(*first == base);
    std::expected<std::vector<std::uint32_t>, Error> last = Test::downloadTexels(image);
    REQUIRE_OK(last);
    CHECK(*last == later);
    std::vector<std::uint32_t> level(second.size());
    REQUIRE_OK(image.download(std::as_writable_bytes(std::span(level)), 1));
    CHECK(level == second);

    CommandList wrong(*device);
    wrong.upload(image, 0, std::as_bytes(std::span(second)));
    CHECK(wrong.getError().has_value());
}

TEST_CASE("copies take a source region and scale when the sizes differ") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    constexpr std::uint32_t red = 0xff0000ffu;
    constexpr std::uint32_t green = 0xff00ff00u;
    std::vector<std::uint32_t> halves(8 * 8);
    for (std::uint32_t index = 0; index < halves.size(); ++index)
        halves[index] = index % 8 < 4 ? red : green;
    Image source;
    Image direct;
    Image scaled;
    REQUIRE_OK(source.open(*device, {.width = 8, .height = 8}));
    REQUIRE_OK(direct.open(*device, {.width = 4, .height = 2}));
    REQUIRE_OK(scaled.open(*device, {.width = 2, .height = 2}));
    REQUIRE_OK(Test::uploadTexels(source, halves));

    CommandList list(*device);
    list.copy(source, direct, {.region = Rect{2, 3, 4, 2}});
    list.copy(source, scaled);
    REQUIRE_OK(Test::execute(*device, std::move(list)));
    std::expected<std::vector<std::uint32_t>, Error> region = Test::downloadTexels(direct);
    REQUIRE_OK(region);
    CHECK(*region == (std::vector<std::uint32_t>{red, red, green, green, red, red, green, green}));
    std::expected<std::vector<std::uint32_t>, Error> small = Test::downloadTexels(scaled);
    REQUIRE_OK(small);
    CHECK(*small == (std::vector<std::uint32_t>{red, green, red, green}));
}

TEST_CASE("passes draw into one level and copies read and write single levels") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    constexpr std::uint32_t red = 0xff0000ffu;
    constexpr std::uint32_t green = 0xff00ff00u;
    constexpr std::uint32_t blue = 0xffff0000u;
    Image chain;
    Image base;
    Image second;
    Image patch;
    Image third;
    REQUIRE_OK(chain.open(*device, {.width = 8, .height = 8, .usage = ImageUsage::ColorAttachment | ImageUsage::Sampled, .mipLevels = 4}));
    REQUIRE_OK(base.open(*device, {.width = 8, .height = 8}));
    REQUIRE_OK(second.open(*device, {.width = 4, .height = 4}));
    REQUIRE_OK(patch.open(*device, {.width = 2, .height = 2}));
    REQUIRE_OK(third.open(*device, {.width = 2, .height = 2}));
    REQUIRE_OK(Test::uploadTexels(patch, std::vector<std::uint32_t>(4, red)));

    CommandList list(*device);
    list.beginRender({.color = &chain, .clearColor = {0.0f, 0.0f, 1.0f, 1.0f}});
    list.endRender();
    list.beginRender({.color = &chain, .clearColor = {0.0f, 1.0f, 0.0f, 1.0f}, .level = 1});
    list.endRender();
    list.copy(patch, chain, {.destinationLevel = 2});
    list.copy(chain, base);
    list.copy(chain, second, {.sourceLevel = 1});
    list.copy(chain, third, {.sourceLevel = 2});
    REQUIRE_OK(Test::execute(*device, std::move(list)));
    std::expected<std::vector<std::uint32_t>, Error> baseTexels = Test::downloadTexels(base);
    REQUIRE_OK(baseTexels);
    CHECK(*baseTexels == std::vector<std::uint32_t>(64, blue));
    std::expected<std::vector<std::uint32_t>, Error> secondTexels = Test::downloadTexels(second);
    REQUIRE_OK(secondTexels);
    CHECK(*secondTexels == std::vector<std::uint32_t>(16, green));
    std::expected<std::vector<std::uint32_t>, Error> thirdTexels = Test::downloadTexels(third);
    REQUIRE_OK(thirdTexels);
    CHECK(*thirdTexels == std::vector<std::uint32_t>(4, red));
    std::vector<std::uint32_t> level(16);
    REQUIRE_OK(chain.download(std::as_writable_bytes(std::span(level)), 1));
    CHECK(level == std::vector<std::uint32_t>(16, green));
    std::vector<std::uint32_t> corner(1);
    REQUIRE_OK(chain.download(std::as_writable_bytes(std::span(corner)), {1, 1, 1, 1}, 2));
    CHECK(corner[0] == red);
    CHECK(chain.download(std::as_writable_bytes(std::span(corner)), 4).error().code == ErrorCode::InvalidArgument);
}

TEST_CASE("a pass clears its color and keeps the depth of an earlier pass") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Image color;
    Image depth;
    REQUIRE_OK(color.open(*device, {.width = 4, .height = 4, .usage = ImageUsage::ColorAttachment | ImageUsage::Sampled}));
    REQUIRE_OK(depth.open(*device, {.width = 4, .height = 4, .format = ImageFormat::D32Float, .usage = ImageUsage::DepthAttachment}));
    CommandList list(*device);
    list.beginRender({.color = &color, .depth = &depth, .clearDepth = 0.25f});
    list.endRender();
    list.beginRender({.color = &color, .depth = &depth, .clearColor = {0.0f, 1.0f, 0.0f, 1.0f}, .clearDepth = 1.0f, .loadDepth = true});
    list.endRender();
    REQUIRE_OK(Test::execute(*device, std::move(list)));
    std::expected<std::vector<std::uint32_t>, Error> texels = Test::downloadTexels(color);
    REQUIRE_OK(texels);
    CHECK(*texels == std::vector<std::uint32_t>(16, 0xff00ff00u));
    std::vector<float> depths(16);
    REQUIRE_OK(depth.download(std::as_writable_bytes(std::span(depths))));
    CHECK(depths == std::vector<float>(16, 0.25f));
}

TEST_CASE("invalid image descriptions fail") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    Image image;
    CHECK(image.open(*device, {.width = 4, .height = 4, .samples = 2}).error().code == ErrorCode::InvalidArgument);
    CHECK(image.open(*device, {.width = 4, .height = 4, .samples = 4}).error().code == ErrorCode::InvalidArgument);
    CHECK(image.open(*device, {.width = 4, .height = 4, .format = ImageFormat::D32FloatS8Uint, .usage = ImageUsage::DepthAttachment | ImageUsage::Sampled})
              .error()
              .code
          == ErrorCode::InvalidArgument);
    CHECK(image.open(*device, {.width = 4, .height = 4, .usage = ImageUsage::ColorAttachment, .mipLevels = 2}).error().code == ErrorCode::InvalidArgument);
}
