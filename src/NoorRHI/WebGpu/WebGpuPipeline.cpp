#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Shaders/WgslModule.h"
#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI {

namespace {

//! The device declares only the pools of each kind that its limits allow, so the other pools of a kind move onto its first one.
std::expected<void, Error> moveUnusedPools(WgslModule& module, const std::array<Backend::PoolBindings, Backend::sampledPoolBindings.size()>& used) {
    for (std::size_t kind = 0; kind < used.size(); ++kind) {
        const Backend::PoolBindings declared = Backend::sampledPoolBindings[kind];
        for (std::uint32_t binding = used[kind].first + used[kind].count; binding < declared.first + declared.count; ++binding)
            if (std::expected<void, Error> moved = module.moveBinding(0, binding, declared.first); !moved)
                return moved;
    }
    return {};
}

wgpu::CullMode getCullMode(const CullMode mode) {
    switch (mode) {
    case CullMode::None:
        return wgpu::CullMode::None;
    case CullMode::Front:
        return wgpu::CullMode::Front;
    case CullMode::Back:
        return wgpu::CullMode::Back;
    }
    return wgpu::CullMode::Back;
}

wgpu::CompareFunction getCompare(const CompareOp op) {
    switch (op) {
    case CompareOp::Never:
        return wgpu::CompareFunction::Never;
    case CompareOp::Less:
        return wgpu::CompareFunction::Less;
    case CompareOp::Equal:
        return wgpu::CompareFunction::Equal;
    case CompareOp::LessOrEqual:
        return wgpu::CompareFunction::LessEqual;
    case CompareOp::Greater:
        return wgpu::CompareFunction::Greater;
    case CompareOp::NotEqual:
        return wgpu::CompareFunction::NotEqual;
    case CompareOp::GreaterOrEqual:
        return wgpu::CompareFunction::GreaterEqual;
    case CompareOp::Always:
        return wgpu::CompareFunction::Always;
    }
    return wgpu::CompareFunction::Always;
}

wgpu::StencilOperation getStencilOp(const StencilOp op) {
    switch (op) {
    case StencilOp::Keep:
        return wgpu::StencilOperation::Keep;
    case StencilOp::Zero:
        return wgpu::StencilOperation::Zero;
    case StencilOp::Replace:
        return wgpu::StencilOperation::Replace;
    case StencilOp::Increment:
        return wgpu::StencilOperation::IncrementClamp;
    case StencilOp::Decrement:
        return wgpu::StencilOperation::DecrementClamp;
    case StencilOp::Invert:
        return wgpu::StencilOperation::Invert;
    }
    return wgpu::StencilOperation::Keep;
}

wgpu::BlendState getBlendState(const BlendMode mode) {
    if (mode == BlendMode::Multiply)
        return {.color = {.operation = wgpu::BlendOperation::Add, .srcFactor = wgpu::BlendFactor::Dst, .dstFactor = wgpu::BlendFactor::Zero},
                .alpha = {.operation = wgpu::BlendOperation::Add, .srcFactor = wgpu::BlendFactor::Zero, .dstFactor = wgpu::BlendFactor::One}};
    const wgpu::BlendFactor colorSource = mode == BlendMode::Alpha ? wgpu::BlendFactor::SrcAlpha : wgpu::BlendFactor::One;
    const wgpu::BlendFactor colorDestination = mode == BlendMode::Additive ? wgpu::BlendFactor::One : wgpu::BlendFactor::OneMinusSrcAlpha;
    const wgpu::BlendFactor alphaDestination = mode == BlendMode::Additive ? wgpu::BlendFactor::One : wgpu::BlendFactor::OneMinusSrcAlpha;
    return {.color = {.operation = wgpu::BlendOperation::Add, .srcFactor = colorSource, .dstFactor = colorDestination},
            .alpha = {.operation = wgpu::BlendOperation::Add, .srcFactor = wgpu::BlendFactor::One, .dstFactor = alphaDestination}};
}

std::expected<void, Error> asShaderError(std::expected<void, Error> result) {
    if (!result && result.error().code == ErrorCode::InvalidArgument)
        result.error().code = ErrorCode::InvalidShader;
    return result;
}

std::expected<Backend::WebGpuPreparedShader, Error> translateModule(const Backend::WebGpuDevice& owner, const std::string_view code) {
    WgslModule wgsl{std::string(code)};
    const std::string& text = wgsl.getText();
    if (text.contains("enable subgroups;") && !owner.features.subgroups)
        return fail(ErrorCode::Unsupported, "a WebGPU shader with subgroup operations needs the subgroups feature");
    //! The cooperative matrix fallback shuffles across groups of eight lanes.
    if (text.contains("subgroupShuffle") && owner.features.minSubgroupSize < 8)
        return fail(ErrorCode::Unsupported, "subgroup shuffles on WebGPU need subgroups of at least 8 lanes");
    if (!owner.storageImages && text.contains("texture_storage_"))
        return fail(ErrorCode::Unsupported, "a WebGPU shader with storage images needs the texture-formats-tier2 feature");
    if (std::expected<void, Error> moved = moveUnusedPools(wgsl, owner.sampledRanges); !moved)
        return std::unexpected(std::move(moved.error()));
    std::expected<std::string, Error> paged = owner.pageHeap(wgsl.getText(), std::array{Backend::heapBinding, Backend::heapReadBinding});
    if (!paged)
        return std::unexpected(std::move(paged.error()));
    return Backend::WebGpuPreparedShader{std::move(*paged)};
}

std::expected<Backend::WebGpuShaderModule, Error> compileModule(Backend::WebGpuDevice& owner, const std::string_view code) {
    std::optional<Backend::WebGpuPreparedShader> prepared;
    {
        std::lock_guard lock(owner.mutex);
        if (auto found = owner.preparedShaders.find(code); found != owner.preparedShaders.end())
            prepared = std::move(owner.preparedShaders.extract(found).mapped());
    }
    if (!prepared) {
        std::expected<Backend::WebGpuPreparedShader, Error> translated = translateModule(owner, code);
        if (!translated)
            return std::unexpected(std::move(translated.error()));
        prepared = std::move(*translated);
    }
    auto text = std::make_shared<const std::string>(std::move(prepared->text));
    wgpu::ShaderSourceWGSL source;
    source.code = wgpu::StringView(text->data(), text->size());
    const wgpu::ShaderModuleDescriptor descriptor{.nextInChain = &source};
    std::lock_guard lock(owner.mutex);
    if (const auto cached = owner.shaderModules.find(code); cached != owner.shaderModules.end())
        return cached->second;
    owner.pushErrorScope();
    wgpu::ShaderModule module = owner.device.CreateShaderModule(&descriptor);
    if (std::expected<void, Error> created = asShaderError(owner.popErrorScope("compiling WGSL")); !created)
        return std::unexpected(std::move(created.error()));
    return owner.shaderModules.emplace(std::string(code), Backend::WebGpuShaderModule{std::move(module), std::move(text)}).first->second;
}

std::expected<Backend::WebGpuShaderModule, Error> createModule(Backend::WebGpuDevice& owner, const Shader& shader) {
    const std::span<const std::byte> bytes = shader.getCode(false, false);
    const std::string_view code(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    {
        std::lock_guard lock(owner.mutex);
        if (const auto cached = owner.shaderModules.find(code); cached != owner.shaderModules.end())
            return cached->second;
    }
    return compileModule(owner, code);
}

Backend::BindingSet getEntryBindings(const Backend::WebGpuShaderModule& module, const Shader& shader) {
    Backend::BindingSet bindings;
    for (const std::uint32_t binding : WgslModule(*module.text).listBindings(0, shader.entryPoint))
        if (binding < bindings.size())
            bindings.set(binding);
    return bindings;
}

bool usesPools(const Backend::BindingSet& bindings) {
    for (std::uint32_t binding = Backend::sampledPoolBindings.front().first; binding <= Backend::samplerBinding; ++binding)
        if (bindings[binding])
            return true;
    return false;
}

wgpu::StringView getEntryPoint(const Shader& shader) {
    return {shader.entryPoint.data(), shader.entryPoint.size()};
}

//! The bool overrides that a specialization sets to true; Dawn refuses a constant that the entry point does not use, so only those get one.
struct Constants {
    explicit Constants(const Shader& shader) {
        if (shader.specialization == 0)
            return;
        const std::span<const std::byte> code = shader.getCode(false, false);
        for (const std::uint32_t id : WgslModule(std::string(reinterpret_cast<const char*>(code.data()), code.size())).listOverrides(shader.entryPoint))
            if (id < 32 && (shader.specialization >> id & 1u) != 0)
                keys.push_back(std::to_string(id));
        for (const std::string& key : keys)
            entries.push_back({.key = {key.data(), key.size()}, .value = 1.0});
    }
    Constants(const Constants&) = delete;
    Constants& operator=(const Constants&) = delete;

    std::vector<std::string> keys;
    std::vector<wgpu::ConstantEntry> entries;
};

template <class Pipeline, class Native>
void finishCompilation(const std::weak_ptr<Pipeline>& weak, const wgpu::CreatePipelineAsyncStatus status, Native native, const wgpu::StringView message) {
    const std::shared_ptr<Pipeline> pipeline = weak.lock();
    if (!pipeline)
        return;
    std::lock_guard lock(pipeline->compilation.mutex);
    pipeline->compilation.finished = true;
    if (status == wgpu::CreatePipelineAsyncStatus::Success) {
        pipeline->pipeline = std::move(native);
        pipeline->ready = true;
        return;
    }
    const ErrorCode code = status == wgpu::CreatePipelineAsyncStatus::ValidationError ? ErrorCode::InvalidShader : ErrorCode::InvalidState;
    pipeline->compilation.error = Error{code, "creating a WebGPU pipeline failed: " + Backend::toString(message)};
}

std::expected<void, Error> waitCompilation(Backend::WebGpuCompilation& compilation) {
    bool finished = false;
    {
        std::lock_guard lock(compilation.mutex);
        finished = compilation.finished;
    }
    if (!finished)
        if (std::expected<void, Error> waited = compilation.device->waitFuture(compilation.future); !waited)
            return waited;
    std::lock_guard lock(compilation.mutex);
    if (compilation.error)
        return std::unexpected(*compilation.error);
    return {};
}

}

namespace Backend {

std::expected<void, Error> prepareShader(NoorRHI::Device& device, const Shader& shader) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    auto& owner = static_cast<WebGpuDevice&>(*Backend::Access::get(device));
    const std::span<const std::byte> bytes = shader.getCode(false, false);
    const std::string_view code(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    {
        std::lock_guard lock(owner.mutex);
        if (owner.shaderModules.contains(code) || owner.preparedShaders.contains(code))
            return {};
    }
    std::expected<WebGpuPreparedShader, Error> prepared = translateModule(owner, code);
    if (!prepared)
        return std::unexpected(std::move(prepared.error()));
    std::lock_guard lock(owner.mutex);
    owner.preparedShaders.try_emplace(std::string(code), std::move(*prepared));
    return {};
}

std::expected<std::vector<std::byte>, Error> replaceModuleFunctions(const Shader& shader, const std::span<const std::string_view> names,
                                                                   const std::span<const std::byte> donor) {
    const std::span<const std::byte> code = shader.getCode(false, false);
    WgslModule module{std::string(reinterpret_cast<const char*>(code.data()), code.size())};
    const std::string_view donorText(reinterpret_cast<const char*>(donor.data()), donor.size());
    for (const std::string_view name : names)
        if (std::expected<void, Error> replaced = module.replaceFunction(name, donorText); !replaced)
            return std::unexpected(std::move(replaced.error()));
    const std::span<const std::byte> bytes = std::as_bytes(std::span(module.getText()));
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

void WebGpuComputePipeline::poll() {
    if (!ready)
        compilation.device->instance.ProcessEvents();
}

std::expected<void, Error> WebGpuComputePipeline::wait() {
    return waitCompilation(compilation);
}

void WebGpuGraphicsPipeline::poll() {
    if (!ready)
        compilation.device->instance.ProcessEvents();
}

std::expected<void, Error> WebGpuGraphicsPipeline::wait() {
    return waitCompilation(compilation);
}

//! Dawn and the browser compile in the background either way, so open() and openAsync() differ only in whether Pipeline waits; a page cannot wait, so the web creates at once.
std::expected<std::shared_ptr<ComputePipeline>, Error> openComputePipeline(NoorRHI::Device& device, const Shader& shader, bool) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (std::expected<void, Error> checked = checkShader(shader, ShaderStage::Compute); !checked)
        return std::unexpected(std::move(checked.error()));
    auto& owner = static_cast<WebGpuDevice&>(*Backend::Access::get(device));
    std::expected<Backend::WebGpuShaderModule, Error> module = createModule(owner, shader);
    if (!module)
        return std::unexpected(std::move(module.error()));
    std::expected<BindLayouts, Error> layouts = owner.getBindLayouts(shader.groups);
    if (!layouts)
        return std::unexpected(std::move(layouts.error()));
    auto result = std::make_shared<WebGpuComputePipeline>();
    result->threadGroupSize = shader.threadGroupSize;
    result->bindings = getEntryBindings(*module, shader);
    result->pools = usesPools(result->bindings);
    result->layouts = *layouts;
    std::expected<wgpu::PipelineLayout, Error> layout = owner.createPipelineLayout(true, {result->pools, result->layouts});
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    wgpu::ComputePipelineDescriptor descriptor{.layout = *layout};
    descriptor.compute.module = module->module;
    descriptor.compute.entryPoint = getEntryPoint(shader);
    const Constants constants(shader);
    descriptor.compute.constantCount = constants.entries.size();
    descriptor.compute.constants = constants.entries.data();
    result->compilation.device = owner.shared_from_this();
    std::lock_guard lock(owner.mutex);
#if defined(__EMSCRIPTEN__)
    owner.pushErrorScope();
    result->pipeline = owner.device.CreateComputePipeline(&descriptor);
    finishCompilation(result->weak_from_this(), wgpu::CreatePipelineAsyncStatus::Success, result->pipeline, {});
    if (std::expected<void, Error> created = owner.popErrorScope("creating a WebGPU pipeline"); !created)
        return std::unexpected(std::move(created.error()));
    return result;
#else
    result->compilation.future = owner.device.CreateComputePipelineAsync(
        &descriptor, wgpu::CallbackMode::AllowProcessEvents,
        [weak = result->weak_from_this()](const wgpu::CreatePipelineAsyncStatus status, wgpu::ComputePipeline pipeline, const wgpu::StringView message) {
            finishCompilation(weak, status, std::move(pipeline), message);
        });
    return result;
#endif
}

std::expected<std::shared_ptr<GraphicsPipeline>, Error> openGraphicsPipeline(NoorRHI::Device& device, const GraphicsPipelineDesc& desc, bool) {
    if (!device)
        return fail(ErrorCode::InvalidState, "the device is not open");
    if (std::expected<void, Error> checked = checkGraphicsPipelineDesc(desc); !checked)
        return std::unexpected(std::move(checked.error()));
    if (desc.state.polygon != PolygonMode::Fill)
        return fail(ErrorCode::Unsupported, "WebGPU draws only filled polygons");
    auto& owner = static_cast<WebGpuDevice&>(*Backend::Access::get(device));
    if (!owner.isRenderable(desc.colorFormat)
        || !std::ranges::all_of(desc.moreColorFormats, [&](const ImageFormat format) { return owner.isRenderable(format); }))
        return fail(ErrorCode::Unsupported, "the WebGPU device cannot render to a color format of the pipeline");
    std::expected<Backend::WebGpuShaderModule, Error> vertex = createModule(owner, desc.vertex);
    if (!vertex)
        return std::unexpected(std::move(vertex.error()));
    std::expected<Backend::WebGpuShaderModule, Error> fragment = createModule(owner, desc.fragment);
    if (!fragment)
        return std::unexpected(std::move(fragment.error()));
    std::expected<std::array<std::span<const BindingKind>, maxBindGroups>, Error> kinds = getGroupKinds(desc);
    if (!kinds)
        return std::unexpected(std::move(kinds.error()));
    std::expected<BindLayouts, Error> layouts = owner.getBindLayouts(*kinds);
    if (!layouts)
        return std::unexpected(std::move(layouts.error()));
    const bool pools = usesPools(getEntryBindings(*vertex, desc.vertex) | getEntryBindings(*fragment, desc.fragment));
    std::expected<wgpu::PipelineLayout, Error> layout = owner.createPipelineLayout(false, {pools, *layouts});
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    const bool usesDepth = desc.depthFormat != ImageFormat::Undefined;
    const wgpu::BlendState blend = getBlendState(desc.state.blend);
    const auto targetOf = [&](const ImageFormat format) {
        return wgpu::ColorTargetState{.format = getWebGpuFormat(format),
                                      .blend = desc.state.blend == BlendMode::Opaque ? nullptr : &blend,
                                      .writeMask = desc.state.colorWrite ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None};
    };
    std::array<wgpu::ColorTargetState, maxColorTargets> targets{targetOf(desc.colorFormat)};
    for (std::size_t index = 0; index < desc.moreColorFormats.size(); ++index)
        targets[index + 1] = targetOf(desc.moreColorFormats[index]);
    const Constants fragmentConstants(desc.fragment);
    const wgpu::FragmentState fragmentState{.module = fragment->module,
                                            .entryPoint = getEntryPoint(desc.fragment),
                                            .constantCount = fragmentConstants.entries.size(),
                                            .constants = fragmentConstants.entries.data(),
                                            .targetCount = desc.moreColorFormats.size() + 1,
                                            .targets = targets.data()};
    const StencilState& stencil = desc.state.stencil;
    const wgpu::StencilFaceState stencilFace{.compare = getCompare(stencil.compare), .passOp = getStencilOp(stencil.pass)};
    const wgpu::DepthStencilState depthState{
        .format = getWebGpuFormat(desc.depthFormat),
        .depthWriteEnabled = desc.state.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False,
        .depthCompare = desc.state.depthTest ? getCompare(desc.state.depthCompare) : wgpu::CompareFunction::Always,
        .stencilFront = stencilFace,
        .stencilBack = stencilFace,
        .stencilReadMask = 0xff,
        .stencilWriteMask = stencil.pass == StencilOp::Keep ? 0u : 0xffu,
    };
    wgpu::RenderPipelineDescriptor descriptor{
        .layout = *layout,
        .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList,
                      .frontFace = desc.state.frontFace == FrontFace::Clockwise ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW,
                      .cullMode = getCullMode(desc.state.cull)},
        .depthStencil = usesDepth ? &depthState : nullptr,
        .multisample = {.count = desc.samples},
        .fragment = &fragmentState};
    descriptor.vertex.module = vertex->module;
    descriptor.vertex.entryPoint = getEntryPoint(desc.vertex);
    const Constants vertexConstants(desc.vertex);
    descriptor.vertex.constantCount = vertexConstants.entries.size();
    descriptor.vertex.constants = vertexConstants.entries.data();
    auto result = std::make_shared<WebGpuGraphicsPipeline>();
    setTarget(*result, desc);
    result->pools = pools;
    result->layouts = *layouts;
    result->compilation.device = owner.shared_from_this();
    std::lock_guard lock(owner.mutex);
#if defined(__EMSCRIPTEN__)
    owner.pushErrorScope();
    result->pipeline = owner.device.CreateRenderPipeline(&descriptor);
    finishCompilation(result->weak_from_this(), wgpu::CreatePipelineAsyncStatus::Success, result->pipeline, {});
    if (std::expected<void, Error> created = owner.popErrorScope("creating a WebGPU pipeline"); !created)
        return std::unexpected(std::move(created.error()));
    return result;
#else
    result->compilation.future = owner.device.CreateRenderPipelineAsync(
        &descriptor, wgpu::CallbackMode::AllowProcessEvents,
        [weak = result->weak_from_this()](const wgpu::CreatePipelineAsyncStatus status, wgpu::RenderPipeline pipeline, const wgpu::StringView message) {
            finishCompilation(weak, status, std::move(pipeline), message);
        });
    return result;
#endif
}

}

}
