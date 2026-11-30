#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <utility>

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include "NoorRHI/NoorRHI.h"
#include "Sdf.h"
#include "Sdf.slang.h"

using namespace NoorRHI;

namespace {

class Canvas final : public SurfaceProvider {
public:
    void measure() {
        double cssWidth = 0.0;
        double cssHeight = 0.0;
        emscripten_get_element_css_size(selector, &cssWidth, &cssHeight);
        const double ratio = emscripten_get_device_pixel_ratio();
        width = static_cast<std::uint32_t>(std::lround(cssWidth * ratio));
        height = static_cast<std::uint32_t>(std::lround(cssHeight * ratio));
    }

    std::uint32_t getWidth() const override { return width; }
    std::uint32_t getHeight() const override { return height; }

private:
    static constexpr const char* selector = "#canvas";

    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

void report(const Error& error) {
    std::fprintf(stderr, "%s\n", error.message.c_str());
    emscripten_cancel_main_loop();
}

class Raymarcher {
public:
    std::expected<void, Error> open() {
        canvas.measure();
        if (std::expected<void, Error> opened = device.open({.applicationName = "NoorRHI SDF raymarcher", .presentation = &canvas}); !opened)
            return opened;
        if (std::expected<void, Error> opened = swapchain.open(device, canvas, {.presentMode = PresentMode::Vsync}); !opened)
            return opened;
        const GraphicsPipelineDesc desc{
            .vertex = Sdf::vertMain, .fragment = Sdf::fragMain, .state = {.cull = CullMode::None}, .colorFormat = swapchain.getFormat()};
        return pipeline.open(device, desc);
    }

    std::expected<void, Error> draw() {
        canvas.measure();
        std::expected<Frame, Error> frame = swapchain.acquire();
        if (!frame)
            return std::unexpected(std::move(frame.error()));
        if (!*frame)
            return {};
        const Image& image = frame->getImage();
        const Sdf::Arguments arguments{.resolution = {static_cast<float>(image.getWidth()), static_cast<float>(image.getHeight())},
                                       .time = static_cast<float>((emscripten_get_now() - start) / 1000.0)};
        CommandList list(device);
        list.beginRender({.color = &image});
        list.draw(pipeline, 3, 1, arguments);
        list.endRender();
        if (std::expected<Token, Error> token = device.submit(std::move(list)); !token)
            return std::unexpected(std::move(token.error()));
        return swapchain.present(std::move(*frame));
    }

private:
    Canvas canvas;
    Device device;
    Swapchain swapchain;
    GraphicsPipeline pipeline;
    double start = emscripten_get_now();
};

}

int main() {
    requestDevice({}, [](std::expected<void, Error> ready) {
        if (!ready)
            return report(ready.error());
        static Raymarcher raymarcher;
        if (std::expected<void, Error> opened = raymarcher.open(); !opened)
            return report(opened.error());
        emscripten_set_main_loop([] {
            if (std::expected<void, Error> drawn = raymarcher.draw(); !drawn)
                report(drawn.error());
        }, 0, false);
    });
}
