#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <format>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include <spirv/unified1/spirv.hpp11>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Shaders/SpirvModule.h"
#include "NoorRHI/Vulkan/Vulkan.h"

namespace NoorRHI {

namespace {

struct MatrixType {
    MatrixComponent component = MatrixComponent::Float16;
    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    std::uint32_t use = 0;
};

bool isSupported(const std::span<const CooperativeMatrixShape> shapes, const MatrixType& type) {
    return std::ranges::any_of(shapes, [&type](const CooperativeMatrixShape& shape) {
        switch (type.use) {
        case 0:
            return shape.a == type.component && shape.m == type.rows && shape.k == type.columns;
        case 1:
            return shape.b == type.component && shape.k == type.rows && shape.n == type.columns;
        default:
            return (shape.c == type.component || shape.result == type.component) && shape.m == type.rows && shape.n == type.columns;
        }
    });
}

//! The device lists the cooperative matrix shapes that it runs, so a module goes native only when the device lists every matrix type that the module declares.
bool supportsMatrices(const std::span<const CooperativeMatrixShape> shapes, const std::span<const std::byte> code) {
    constexpr std::uint32_t opTypeFloat = 22;
    constexpr std::uint32_t opConstant = 43;
    constexpr std::uint32_t opTypeCooperativeMatrix = 4456;
    if (shapes.empty() || code.size() % sizeof(std::uint32_t) != 0)
        return false;
    std::vector<std::uint32_t> words(code.size() / sizeof(std::uint32_t));
    std::memcpy(words.data(), code.data(), code.size());
    std::unordered_map<std::uint32_t, MatrixComponent> components;
    std::unordered_map<std::uint32_t, std::uint32_t> constants;
    std::vector<std::array<std::uint32_t, 5>> matrices;
    for (std::size_t offset = 5; offset < words.size();) {
        const std::uint32_t opcode = words[offset] & 0xffffu;
        const std::uint32_t count = words[offset] >> 16;
        if (count == 0 || offset + count > words.size())
            return false;
        const std::span<const std::uint32_t> operands(words.data() + offset + 1, count - 1);
        if (opcode == opTypeFloat && operands.size() >= 2 && (operands[1] == 16 || operands[1] == 32))
            components.emplace(operands[0], operands[1] == 16 ? MatrixComponent::Float16 : MatrixComponent::Float32);
        if (opcode == opConstant && operands.size() == 3)
            constants.emplace(operands[1], operands[2]);
        if (opcode == opTypeCooperativeMatrix && operands.size() == 6)
            matrices.push_back({operands[1], operands[3], operands[4], operands[5], 0});
        offset += count;
    }
    for (const auto& [component, rows, columns, use, unused] : matrices) {
        const auto found = components.find(component);
        if (found == components.end() || !constants.contains(rows) || !constants.contains(columns) || !constants.contains(use))
            return false;
        if (!isSupported(shapes, {found->second, constants[rows], constants[columns], constants[use]}))
            return false;
    }
    return true;
}

vk::CullModeFlags getCullMode(const CullMode mode) {
    switch (mode) {
    case CullMode::None:
        return vk::CullModeFlagBits::eNone;
    case CullMode::Front:
        return vk::CullModeFlagBits::eFront;
    case CullMode::Back:
        return vk::CullModeFlagBits::eBack;
    }
    return vk::CullModeFlagBits::eBack;
}

vk::PolygonMode getPolygonMode(const PolygonMode mode) {
    switch (mode) {
    case PolygonMode::Fill:
        return vk::PolygonMode::eFill;
    case PolygonMode::Line:
        return vk::PolygonMode::eLine;
    case PolygonMode::Point:
        return vk::PolygonMode::ePoint;
    }
    return vk::PolygonMode::eFill;
}

vk::CompareOp getCompareOp(const CompareOp op) {
    switch (op) {
    case CompareOp::Never:
        return vk::CompareOp::eNever;
    case CompareOp::Less:
        return vk::CompareOp::eLess;
    case CompareOp::Equal:
        return vk::CompareOp::eEqual;
    case CompareOp::LessOrEqual:
        return vk::CompareOp::eLessOrEqual;
    case CompareOp::Greater:
        return vk::CompareOp::eGreater;
    case CompareOp::NotEqual:
        return vk::CompareOp::eNotEqual;
    case CompareOp::GreaterOrEqual:
        return vk::CompareOp::eGreaterOrEqual;
    case CompareOp::Always:
        return vk::CompareOp::eAlways;
    }
    return vk::CompareOp::eAlways;
}

vk::StencilOp getStencilOp(const StencilOp op) {
    switch (op) {
    case StencilOp::Keep:
        return vk::StencilOp::eKeep;
    case StencilOp::Zero:
        return vk::StencilOp::eZero;
    case StencilOp::Replace:
        return vk::StencilOp::eReplace;
    case StencilOp::Increment:
        return vk::StencilOp::eIncrementAndClamp;
    case StencilOp::Decrement:
        return vk::StencilOp::eDecrementAndClamp;
    case StencilOp::Invert:
        return vk::StencilOp::eInvert;
    }
    return vk::StencilOp::eKeep;
}

vk::PipelineColorBlendAttachmentState getBlendState(const BlendMode mode, const bool colorWrite) {
    vk::PipelineColorBlendAttachmentState blend;
    if (colorWrite)
        blend.colorWriteMask =
            vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    if (mode == BlendMode::Opaque)
        return blend;
    blend.blendEnable = vk::True;
    blend.colorBlendOp = vk::BlendOp::eAdd;
    blend.alphaBlendOp = vk::BlendOp::eAdd;
    if (mode == BlendMode::Multiply) {
        blend.srcColorBlendFactor = vk::BlendFactor::eDstColor;
        blend.dstColorBlendFactor = vk::BlendFactor::eZero;
        blend.srcAlphaBlendFactor = vk::BlendFactor::eZero;
        blend.dstAlphaBlendFactor = vk::BlendFactor::eOne;
        return blend;
    }
    blend.srcAlphaBlendFactor = vk::BlendFactor::eOne;
    blend.dstAlphaBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
    blend.srcColorBlendFactor = mode == BlendMode::Alpha ? vk::BlendFactor::eSrcAlpha : vk::BlendFactor::eOne;
    blend.dstColorBlendFactor = mode == BlendMode::Additive ? vk::BlendFactor::eOne : vk::BlendFactor::eOneMinusSrcAlpha;
    if (mode == BlendMode::Additive)
        blend.dstAlphaBlendFactor = vk::BlendFactor::eOne;
    return blend;
}

//! The changes that a callable shader needs to work with the slangc output and the NVIDIA driver.
std::vector<std::uint32_t> fixCallable(const std::span<const std::byte> code) {
    std::vector<std::uint32_t> words(code.size() / sizeof(std::uint32_t));
    std::memcpy(words.data(), code.data(), words.size() * sizeof(std::uint32_t));
    constexpr std::size_t header = 5;
    for (std::size_t at = header; at < words.size();) {
        const std::uint32_t count = words[at] >> 16;
        if (count == 0 || at + count > words.size())
            break;
        const auto op = static_cast<spv::Op>(words[at] & 0xffffu);
        //! slangc counts the payload as a space and moves the bindless heap to the next set, so the descriptor sets go back to the bindless set.
        if (op == spv::Op::OpDecorate && count == 4 && words[at + 2] == static_cast<std::uint32_t>(spv::Decoration::DescriptorSet))
            words[at + 3] = Backend::bindlessSet;
        //! The NVIDIA driver faults on calls that stay calls in a callable shader, so every function may inline.
        if (op == spv::Op::OpFunction && count == 5)
            words[at + 3] &= ~static_cast<std::uint32_t>(spv::FunctionControlMask::DontInline);
        at += count;
    }
    return words;
}
}

namespace Backend {

std::expected<vk::UniqueShaderModule, Error> createShaderModule(const VulkanDevice& device, const Shader& shader) {
    const bool rayTracing = device.features.hardwareRayTracing;
    std::span<const std::byte> code = shader.getCode(rayTracing, false);
    if (const std::span<const std::byte> matrices = shader.getCode(rayTracing, true); matrices.data() != code.data()) {
        if (supportsMatrices(device.features.cooperativeMatrixShapes, matrices))
            code = matrices;
        else if (!device.features.subgroups || device.features.minSubgroupSize < 8 || !device.subgroupExtendedTypes)
            return fail(ErrorCode::Unsupported, "cooperative matrices without the extension need subgroups of at least 8 lanes with 16-bit operations");
    }
    if (code.empty() || code.size() % sizeof(std::uint32_t) != 0 || reinterpret_cast<std::uintptr_t>(code.data()) % alignof(std::uint32_t) != 0)
        return fail(ErrorCode::InvalidShader, "SPIR-V code must be a 4-byte aligned sequence of 32-bit words");
    if (shader.stage == ShaderStage::Callable) {
        const std::vector<std::uint32_t> words = fixCallable(code);
        return checkVulkan(device.device->createShaderModuleUnique({{}, words.size() * sizeof(std::uint32_t), words.data()}), "vkCreateShaderModule");
    }
    return checkVulkan(device.device->createShaderModuleUnique({{}, code.size(), reinterpret_cast<const std::uint32_t*>(code.data())}), "vkCreateShaderModule");
}

std::expected<void, Error> CompileState::wait() {
    std::unique_lock lock(mutex);
    done.wait(lock, [this] { return finished; });
    if (error)
        return std::unexpected(*error);
    return {};
}

void CompileState::finish(Compilation& pipeline, std::expected<void, Error> result) {
    std::lock_guard lock(mutex);
    finished = true;
    if (!result)
        error = std::move(result.error());
    pipeline.ready = !error;
    done.notify_all();
}

void VulkanDevice::compile(std::function<void()> job) {
    std::lock_guard lock(compileMutex);
    if (compileThreads.empty()) {
        //! The driver compiles one pipeline per thread, so a scene with many kernels takes all cores.
        const std::uint32_t threads = std::max(std::thread::hardware_concurrency(), 1u);
        for (std::uint32_t index = 0; index < threads; ++index)
            compileThreads.emplace_back([this] {
                std::unique_lock lock(compileMutex);
                while (true) {
                    compileSignal.wait(lock, [this] { return stopCompiling || !compileJobs.empty(); });
                    if (compileJobs.empty())
                        return;
                    std::function<void()> next = std::move(compileJobs.front());
                    compileJobs.pop_front();
                    lock.unlock();
                    next();
                    lock.lock();
                }
            });
    }
    compileJobs.push_back(std::move(job));
    compileSignal.notify_one();
}

VulkanComputePipeline::~VulkanComputePipeline() {
    if (!device)
        return;
    static_cast<void>(state.wait());
    if (pipeline)
        device->retire([owner = device.get(), pipeline = this->pipeline] { owner->device->destroyPipeline(pipeline); });
}

VulkanGraphicsPipeline::~VulkanGraphicsPipeline() {
    if (!device)
        return;
    static_cast<void>(state.wait());
    if (pipeline)
        device->retire([owner = device.get(), pipeline = this->pipeline] { owner->device->destroyPipeline(pipeline); });
}

namespace {

//! Prints the statistics of each executable of a pipeline, as its registers and spills, to stderr.
void printStatistics(const VulkanDevice& owner, const vk::Pipeline pipeline, const std::string& name) {
    const vk::ResultValue<std::vector<vk::PipelineExecutablePropertiesKHR>> executables = owner.device->getPipelineExecutablePropertiesKHR({pipeline});
    if (executables.result != vk::Result::eSuccess)
        return;
    for (std::uint32_t index = 0; index < executables.value.size(); ++index) {
        const vk::ResultValue<std::vector<vk::PipelineExecutableStatisticKHR>> statistics = owner.device->getPipelineExecutableStatisticsKHR({pipeline, index});
        if (statistics.result != vk::Result::eSuccess)
            continue;
        std::string line = std::format("[NoorRHI statistics] {}", name);
        for (const vk::PipelineExecutableStatisticKHR& statistic : statistics.value) {
            const std::string_view label(statistic.name.data());
            switch (statistic.format) {
            case vk::PipelineExecutableStatisticFormatKHR::eBool32: line += std::format(" | {} {}", label, statistic.value.b32 != 0); break;
            case vk::PipelineExecutableStatisticFormatKHR::eInt64: line += std::format(" | {} {}", label, statistic.value.i64); break;
            case vk::PipelineExecutableStatisticFormatKHR::eUint64: line += std::format(" | {} {}", label, statistic.value.u64); break;
            case vk::PipelineExecutableStatisticFormatKHR::eFloat64: line += std::format(" | {} {}", label, statistic.value.f64); break;
            }
        }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
}

std::expected<vk::Pipeline, Error> createComputePipeline(const VulkanDevice& owner, const Shader& shader, const vk::PipelineLayout layout) {
    std::expected<vk::UniqueShaderModule, Error> module = createShaderModule(owner, shader);
    if (!module)
        return std::unexpected(std::move(module.error()));
    const std::string entryPoint(shader.entryPoint);
    const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, **module, entryPoint.c_str());
    const vk::PipelineCreateFlags flags = owner.reportsStatistics ? vk::PipelineCreateFlagBits::eCaptureStatisticsKHR : vk::PipelineCreateFlags{};
    std::expected<vk::Pipeline, Error> pipeline =
        checkVulkan(owner.device->createComputePipeline(owner.getPipelineCache(true), {flags, stage, layout}), "vkCreateComputePipelines");
    if (pipeline && owner.reportsStatistics)
        printStatistics(owner, *pipeline, entryPoint);
    return pipeline;
}

std::expected<vk::Pipeline, Error> createGraphicsPipeline(const VulkanDevice& owner, const GraphicsPipelineDesc& desc, const MoreColorFormats& moreColorFormats,
                                                          const std::uint32_t colorCount, const vk::PipelineLayout layout) {
    std::expected<vk::UniqueShaderModule, Error> vertex = createShaderModule(owner, desc.vertex);
    if (!vertex)
        return std::unexpected(std::move(vertex.error()));
    std::expected<vk::UniqueShaderModule, Error> fragment = createShaderModule(owner, desc.fragment);
    if (!fragment)
        return std::unexpected(std::move(fragment.error()));
    const std::string vertexEntry(desc.vertex.entryPoint);
    const std::string fragmentEntry(desc.fragment.entryPoint);
    const std::array stages{
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, **vertex, vertexEntry.c_str()),
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, **fragment, fragmentEntry.c_str()),
    };
    const vk::PipelineVertexInputStateCreateInfo vertexInput;
    const vk::PipelineInputAssemblyStateCreateInfo inputAssembly({}, vk::PrimitiveTopology::eTriangleList);
    const vk::PipelineViewportStateCreateInfo viewport({}, 1, nullptr, 1, nullptr);
    const vk::PipelineRasterizationStateCreateInfo raster(
        {}, vk::False, vk::False, getPolygonMode(desc.state.polygon), getCullMode(desc.state.cull),
        desc.state.frontFace == FrontFace::Clockwise ? vk::FrontFace::eClockwise : vk::FrontFace::eCounterClockwise, vk::False, 0, 0, 0, 1.0f);
    const vk::PipelineMultisampleStateCreateInfo multisample({}, static_cast<vk::SampleCountFlagBits>(desc.samples));
    const StencilState& stencil = desc.state.stencil;
    const vk::StencilOpState stencilOps(vk::StencilOp::eKeep, getStencilOp(stencil.pass), vk::StencilOp::eKeep, getCompareOp(stencil.compare), 0xff,
                                        stencil.pass == StencilOp::Keep ? 0u : 0xffu, 0);
    vk::PipelineDepthStencilStateCreateInfo depth;
    depth.depthTestEnable = desc.state.depthTest;
    depth.depthWriteEnable = desc.state.depthWrite;
    depth.depthCompareOp = getCompareOp(desc.state.depthCompare);
    depth.stencilTestEnable = stencil.isEnabled();
    depth.front = stencilOps;
    depth.back = stencilOps;
    std::array<vk::PipelineColorBlendAttachmentState, maxColorTargets> blends;
    blends.fill(getBlendState(desc.state.blend, desc.state.colorWrite));
    const vk::PipelineColorBlendStateCreateInfo colorBlend({}, vk::False, vk::LogicOp::eCopy, colorCount, blends.data());
    constexpr std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor, vk::DynamicState::eStencilReference};
    const vk::PipelineDynamicStateCreateInfo dynamic({}, dynamicStates);
    std::array<vk::Format, maxColorTargets> colorFormats{getVulkanFormat(desc.colorFormat)};
    for (std::uint32_t index = 1; index < colorCount; ++index)
        colorFormats[index] = getVulkanFormat(moreColorFormats[index - 1]);
    const vk::Format depthFormat = owner.getFormat(desc.depthFormat);
    vk::PipelineRenderingCreateInfo rendering({}, colorCount, colorFormats.data(), hasDepthComponent(depthFormat) ? depthFormat : vk::Format::eUndefined);
    if (getFormatInfo(desc.depthFormat).stencil)
        rendering.stencilAttachmentFormat = depthFormat;

    vk::GraphicsPipelineCreateInfo info;
    info.setStages(stages)
        .setPVertexInputState(&vertexInput)
        .setPInputAssemblyState(&inputAssembly)
        .setPViewportState(&viewport)
        .setPRasterizationState(&raster)
        .setPMultisampleState(&multisample)
        .setPDepthStencilState(&depth)
        .setPColorBlendState(&colorBlend)
        .setPDynamicState(&dynamic)
        .setLayout(layout)
        .setPNext(&rendering);
    return checkVulkan(owner.device->createGraphicsPipeline(owner.getPipelineCache(true), info), "vkCreateGraphicsPipelines");
}

template <class Pipeline>
std::expected<void, Error> setLayouts(VulkanDevice& owner, Pipeline& pipeline, const std::array<std::span<const BindingKind>, maxBindGroups>& kinds) {
    std::expected<BindLayouts, Error> layouts = owner.getBindLayouts(kinds);
    if (!layouts)
        return std::unexpected(std::move(layouts.error()));
    std::expected<vk::PipelineLayout, Error> layout = owner.getPipelineLayout(*layouts);
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    pipeline.layouts = std::move(*layouts);
    pipeline.layout = *layout;
    return {};
}

template <class Pipeline, class Create>
void start(VulkanDevice& owner, Pipeline& result, const bool background, Create create) {
    auto job = [&result, create = std::move(create)] {
        std::expected<vk::Pipeline, Error> created = create(*result.device);
        if (created)
            result.pipeline = *created;
        result.state.finish(result, created.transform([](vk::Pipeline) {}));
    };
    if (!background)
        return job();
    owner.compile(std::move(job));
}

}

std::expected<void, Error> prepareShader(NoorRHI::Device& device, const Shader&) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    return {};
}

std::expected<std::vector<std::byte>, Error> replaceModuleFunctions(const Shader& shader, const std::span<const std::string_view> names,
                                                                   const std::span<const std::byte> donor) {
    const std::span<const std::byte> code = shader.getCode(false, false);
    const auto toWords = [](const std::span<const std::byte> bytes) {
        return std::span(reinterpret_cast<const std::uint32_t*>(bytes.data()), bytes.size() / sizeof(std::uint32_t));
    };
    SpirvModule module;
    if (std::expected<void, Error> read = module.read(toWords(code)); !read)
        return std::unexpected(std::move(read.error()));
    for (const std::string_view name : names)
        if (std::expected<void, Error> replaced = module.replaceFunction(name, toWords(donor)); !replaced)
            return std::unexpected(std::move(replaced.error()));
    const std::vector<std::uint32_t> words = module.write();
    const std::span<const std::byte> bytes = std::as_bytes(std::span(words));
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

std::expected<std::shared_ptr<ComputePipeline>, Error> openComputePipeline(NoorRHI::Device& device, const Shader& shader, const bool background) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (std::expected<void, Error> checked = checkShader(shader, ShaderStage::Compute); !checked)
        return std::unexpected(std::move(checked.error()));
    auto& owner = static_cast<VulkanDevice&>(*Backend::Access::get(device));
    auto result = std::make_shared<VulkanComputePipeline>();
    result->device = owner.shared_from_this();
    result->threadGroupSize = shader.threadGroupSize;
    if (std::expected<void, Error> laid = setLayouts(owner, *result, shader.groups); !laid)
        return std::unexpected(std::move(laid.error()));
    start(owner, *result, background,
          [shader, layout = result->layout](const VulkanDevice& compiler) { return createComputePipeline(compiler, shader, layout); });
    return result;
}

std::expected<std::shared_ptr<GraphicsPipeline>, Error> openGraphicsPipeline(NoorRHI::Device& device, const GraphicsPipelineDesc& desc, const bool background) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (std::expected<void, Error> checked = checkGraphicsPipelineDesc(desc); !checked)
        return std::unexpected(std::move(checked.error()));
    std::expected<std::array<std::span<const BindingKind>, maxBindGroups>, Error> kinds = getGroupKinds(desc);
    if (!kinds)
        return std::unexpected(std::move(kinds.error()));
    auto& owner = static_cast<VulkanDevice&>(*Backend::Access::get(device));
    auto result = std::make_shared<VulkanGraphicsPipeline>();
    result->device = owner.shared_from_this();
    setTarget(*result, desc);
    if (std::expected<void, Error> laid = setLayouts(owner, *result, *kinds); !laid)
        return std::unexpected(std::move(laid.error()));
    start(owner, *result, background,
          [desc, moreColorFormats = result->moreColorFormats, colorCount = result->colorCount, layout = result->layout](const VulkanDevice& compiler) {
              return createGraphicsPipeline(compiler, desc, moreColorFormats, colorCount, layout);
          });
    return result;
}

}

}
