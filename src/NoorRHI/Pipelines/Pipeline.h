#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "NoorRHI/Core/Bindings.h"
#include "NoorRHI/Core/Error.h"
#include "NoorRHI/Core/Format.h"
#include "NoorRHI/Core/Types.h"

namespace NoorRHI {

class Device;
namespace Backend {
struct Access;
struct ComputePipeline;
struct GraphicsPipeline;
}

enum class ShaderStage : std::uint8_t { Compute, Vertex, Fragment, RayGeneration, Miss, ClosestHit, AnyHit, Intersection, Callable };

//! noorrhi_add_shaders generates one per entry point, with module code indexed by hardware ray tracing (bit 0) and cooperative matrices (bit 1).
struct Shader {
    std::array<std::span<const std::byte>, 4> code;
    std::string_view entryPoint;
    ShaderStage stage = ShaderStage::Compute;
    DispatchSize threadGroupSize;
    std::uint32_t fallbackIndex = 0;
    //! The binding kinds of each ParameterBlock of the module, in the order of declaration.
    std::array<std::span<const BindingKind>, maxBindGroups> groups{};
    //! Whether the disk keeps the compiled pipeline while it is in use; a pipeline of passing code, as one scene's, shares a bounded space with others.
    bool keepsPipeline = true;
    //! Bit n sets the bool specialization constant with id n, a WGSL override, to true when a compute pipeline opens; the others keep their defaults.
    std::uint32_t specialization = 0;

    std::span<const std::byte> getCode(const bool hardwareRayTracing, const bool cooperativeMatrices) const {
        return code[static_cast<std::size_t>(hardwareRayTracing) | static_cast<std::size_t>(cooperativeMatrices) << 1];
    }
    const std::byte* getSource() const { return code[0].data(); }
    explicit operator bool() const { return !code[0].empty(); }
};

enum class CullMode : std::uint8_t { None, Front, Back };
enum class FrontFace : std::uint8_t { CounterClockwise, Clockwise };
enum class PolygonMode : std::uint8_t { Fill, Line, Point };
enum class CompareOp : std::uint8_t { Never, Less, Equal, LessOrEqual, Greater, NotEqual, GreaterOrEqual, Always };
enum class BlendMode : std::uint8_t { Opaque, Alpha, PremultipliedAlpha, Additive, Multiply };
enum class StencilOp : std::uint8_t { Keep, Zero, Replace, Increment, Decrement, Invert };

struct StencilState {
    CompareOp compare = CompareOp::Always;
    StencilOp pass = StencilOp::Keep;

    bool isEnabled() const { return compare != CompareOp::Always || pass != StencilOp::Keep; }
};

struct GraphicsState {
    CullMode cull = CullMode::Back;
    FrontFace frontFace = FrontFace::CounterClockwise;
    PolygonMode polygon = PolygonMode::Fill;
    CompareOp depthCompare = CompareOp::LessOrEqual;
    bool depthTest = false;
    bool depthWrite = false;
    BlendMode blend = BlendMode::Opaque;
    bool colorWrite = true;
    StencilState stencil;
};

inline constexpr std::uint32_t maxColorTargets = 8;

struct GraphicsPipelineDesc {
    Shader vertex;
    Shader fragment;
    GraphicsState state;
    ImageFormat colorFormat = ImageFormat::Rgba8Unorm;
    //! The formats of the color targets after the first; every target uses the blend and color write of the state.
    std::span<const ImageFormat> moreColorFormats;
    ImageFormat depthFormat = ImageFormat::Undefined;
    std::uint32_t samples = 1;
};

class ComputePipeline {
public:
    [[nodiscard]] std::expected<void, Error> open(Device& device, const Shader& shader);
    //! Returns once the compilation starts; the shader code must stay valid until the pipeline is ready.
    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, const Shader& shader);
    bool isReady() const;
    [[nodiscard]] std::expected<void, Error> wait() const;

    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    std::shared_ptr<Backend::ComputePipeline> backend;
};

class GraphicsPipeline {
public:
    [[nodiscard]] std::expected<void, Error> open(Device& device, const GraphicsPipelineDesc& desc);
    //! Returns once the compilation starts; the shader code must stay valid until the pipeline is ready.
    [[nodiscard]] std::expected<void, Error> openAsync(Device& device, const GraphicsPipelineDesc& desc);
    bool isReady() const;
    [[nodiscard]] std::expected<void, Error> wait() const;

    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    std::shared_ptr<Backend::GraphicsPipeline> backend;
};

[[nodiscard]] std::expected<void, Error> prepareShader(Device& device, const Shader& shader);
//! The module code of shader with each named function replaced by the function of that name in donor, which is module code of the same device.
[[nodiscard]] std::expected<std::vector<std::byte>, Error> replaceFunctions(const Shader& shader, std::span<const std::string_view> names,
                                                                           std::span<const std::byte> donor);

}
