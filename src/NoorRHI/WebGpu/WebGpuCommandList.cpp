#include <algorithm>
#include <cstring>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRHI/WebGpu/WebGpu.h"

namespace NoorRHI {

CommandList::CommandList(Device& device, const Queue queue) {
    if (!device)
        return;
    auto list = std::make_unique<Backend::WebGpuCommandList>();
    list->device = static_cast<Backend::WebGpuDevice&>(*Backend::Access::get(device)).shared_from_this();
    list->id = list->device->openList(*list);
    list->queue = queue;
    backend = std::move(list);
}

namespace Backend {

WebGpuCommandList::~WebGpuCommandList() {
    if (device)
        device->closeList(*this);
}

namespace {

std::shared_ptr<WebGpuImage> getImage(const Image& image) {
    return const_cast<WebGpuImage&>(static_cast<const WebGpuImage&>(image)).shared_from_this();
}

bool isInHeap(const WebGpuDevice& device, const std::uint64_t address) {
    return address % 4 == 0 && (address >> 32) < device.heaps.size() && (address >= heapReservedBytes || (address >> 32) != 0);
}

bool isPlain(const std::uint64_t address) {
    return address % 4 == 0 && address >= heapReservedBytes && address <= addressOffsetMask;
}

std::uint32_t getWord(const std::uint64_t address) {
    return static_cast<std::uint32_t>((address & addressOffsetMask) / 4);
}

//! emdawnwebgpu passes kQuerySetIndexUndefined to the browser as 4294967295, so an unused write goes to a scratch slot.
wgpu::PassTimestampWrites getTimestampWrites(const wgpu::QuerySet& querySet, const bool begin, const bool end) {
    return {.querySet = querySet,
            .beginningOfPassWriteIndex = begin ? timestampBeginSlot : timestampScratchBeginSlot,
            .endOfPassWriteIndex = end ? timestampEndSlot : timestampScratchEndSlot};
}

}

std::uint32_t WebGpuCommandList::place(const std::span<const std::byte> data) {
    if (data.empty() || !check(data.size() <= argumentWindowBytes, ErrorCode::InvalidArgument, "WebGPU arguments are at most 4096 bytes"))
        return 0;
    arguments.resize(alignUp(arguments.size(), device->limits.minStorageBufferOffsetAlignment));
    const auto offset = static_cast<std::uint32_t>(arguments.size());
    arguments.insert(arguments.end(), data.begin(), data.end());
    return offset;
}

void WebGpuCommandList::dispatch(const ComputePipeline& pipeline, const DispatchSize groups, const std::span<const std::byte> data) {
    if (!checkGroups(pipeline.layouts))
        return;
    commands.emplace_back(DispatchCommand{static_cast<const WebGpuComputePipeline&>(pipeline).shared_from_this(), groups, 0, place(data)});
}

void WebGpuCommandList::dispatchIndirect(const ComputePipeline& pipeline, const std::uint64_t groups, const std::span<const std::byte> data) {
    if (!checkGroups(pipeline.layouts))
        return;
    if (!check(groups % 4 == 0 && groups >= heapReservedBytes && groups <= addressOffsetMask, ErrorCode::InvalidArgument,
               "the indirect arguments are not in a buffer of this device"))
        return;
    commands.emplace_back(DispatchCommand{static_cast<const WebGpuComputePipeline&>(pipeline).shared_from_this(), {}, groups, place(data)});
    ++indirectDispatches;
}

void WebGpuCommandList::beginConcurrent() {
    commands.emplace_back(ConcurrentCommand{true});
}

void WebGpuCommandList::endConcurrent() {
    commands.emplace_back(ConcurrentCommand{false});
}

void WebGpuCommandList::beginRender(const RenderTarget& target) {
    BeginRenderCommand begin;
    begin.color = getImage(*Backend::Access::get(*target.color));
    if (target.depth)
        begin.depth = getImage(*Backend::Access::get(*target.depth));
    if (target.resolve)
        begin.resolve = getImage(*Backend::Access::get(*target.resolve));
    for (const ColorTarget& more : target.moreColors)
        begin.moreColors.push_back({getImage(*Backend::Access::get(*more.color)), more.resolve ? getImage(*Backend::Access::get(*more.resolve)) : nullptr});
    begin.clear = target.clear;
    begin.clearColor = target.clearColor;
    begin.clearDepth = target.clearDepth;
    begin.clearStencil = target.clearStencil;
    begin.loadDepth = target.loadDepth;
    begin.level = target.level;
    renderBegin = commands.size();
    commands.emplace_back(std::move(begin));
}

void WebGpuCommandList::endRender(const RenderEnd& end) {
    //! The pass replays at submit, so its start still takes the resolve image and the store operations.
    auto& begin = std::get<BeginRenderCommand>(commands[renderBegin]);
    if (end.resolve)
        begin.resolve = getImage(*Backend::Access::get(*end.resolve));
    begin.keepColor = end.keepColor;
    begin.keepDepth = end.keepDepth;
    commands.emplace_back(EndRenderCommand{});
}

void WebGpuCommandList::setScissor(const Rect& rect) {
    commands.emplace_back(ScissorCommand{rect});
}

void WebGpuCommandList::setStencilReference(const std::uint32_t reference) {
    commands.emplace_back(StencilReferenceCommand{reference});
}

void WebGpuCommandList::draw(const GraphicsPipeline& pipeline, const std::uint32_t vertexCount, const std::uint32_t instanceCount,
                             const std::span<const std::byte> data) {
    if (!checkGroups(pipeline.layouts))
        return;
    commands.emplace_back(DrawCommand{.pipeline = static_cast<const WebGpuGraphicsPipeline&>(pipeline).shared_from_this(),
                                      .elementCount = vertexCount,
                                      .instanceCount = instanceCount,
                                      .root = place(data)});
}

void WebGpuCommandList::drawIndexed(const GraphicsPipeline& pipeline, const std::uint64_t indices, const std::uint32_t indexCount,
                                    const std::uint32_t instanceCount, const std::span<const std::byte> data) {
    if (!checkGroups(pipeline.layouts))
        return;
    if (!check(isPlain(indices), ErrorCode::InvalidArgument, "on WebGPU the indices of a draw are in a plain buffer of this device"))
        return;
    commands.emplace_back(DrawCommand{.pipeline = static_cast<const WebGpuGraphicsPipeline&>(pipeline).shared_from_this(),
                                      .elementCount = indexCount,
                                      .instanceCount = instanceCount,
                                      .indices = indices,
                                      .root = place(data)});
}

//! A render pass reads draws only from the plain heap, so a draw with a count copies its draws there before the pass and zeroes the instances past the count.
void WebGpuCommandList::drawIndirect(const GraphicsPipeline& pipeline, const IndirectDraw& draw, const std::span<const std::byte> data) {
    constexpr std::uint32_t maxCountedDraws = 65535u * 64u;
    if (!checkGroups(pipeline.layouts))
        return;
    if (!check(device->indirectDraws, ErrorCode::Unsupported, "indirect draws need a device that opens with DeviceNeeds::indirectDraws"))
        return;
    if (!check(draw.indices == 0 || isPlain(draw.indices), ErrorCode::InvalidArgument, "on WebGPU the indices of a draw are in a plain buffer of this device"))
        return;
    DrawCommand command{.pipeline = static_cast<const WebGpuGraphicsPipeline&>(pipeline).shared_from_this(),
                        .indices = draw.indices,
                        .indirect = draw.commands,
                        .drawCount = draw.maxDraws};
    if (draw.count == 0) {
        if (!check(isPlain(draw.commands), ErrorCode::InvalidArgument, "on WebGPU indirect draws without a count are in a plain buffer of this device"))
            return;
        command.root = place(data);
        commands.emplace_back(std::move(command));
        return;
    }
    if (!check(isInHeap(*device, draw.commands) && isInHeap(*device, draw.count), ErrorCode::InvalidArgument,
               "the indirect draws or their count are not in a buffer of this device")
        || !check(draw.maxDraws <= maxCountedDraws, ErrorCode::InvalidArgument, "a WebGPU draw with a count has at most 4194240 draws"))
        return;
    const bool indexed = draw.indices != 0;
    const std::uint32_t flags =
        static_cast<std::uint32_t>(indexed) << 31 | static_cast<std::uint32_t>(draw.commands >> 32) << 30 | static_cast<std::uint32_t>(draw.count >> 32) << 29;
    const std::array job{getWord(draw.commands), getWord(draw.count), getWord(drawScratchBytes), draw.maxDraws | flags};
    std::get<BeginRenderCommand>(commands[renderBegin]).counts.push_back({place(std::as_bytes(std::span(job))), draw.maxDraws});
    command.indirect = drawScratchBytes;
    command.scratch = true;
    command.root = place(data);
    commands.emplace_back(std::move(command));
    drawScratchBytes += std::uint64_t{draw.maxDraws} * (indexed ? sizeof(DrawIndexedArgs) : sizeof(DrawArgs));
}

void WebGpuCommandList::copy(const Image& source, const Image& destination, const Rect& sourceRegion, const std::uint32_t sourceLevel,
                             const std::uint32_t destinationLevel) {
    std::shared_ptr<WebGpuImage> from = getImage(source);
    std::shared_ptr<WebGpuImage> to = getImage(destination);
    const bool direct = sourceRegion.width == to->widthOf(destinationLevel) && sourceRegion.height == to->heightOf(destinationLevel) && from->format == to->format;
    if (!direct
        && !check(device->isFilterable(from->format) && device->isRenderable(to->format), ErrorCode::Unsupported,
                  "a scaled WebGPU copy needs a filterable source format and a renderable destination format"))
        return;
    commands.emplace_back(CopyCommand{std::move(from), std::move(to), sourceRegion, sourceLevel, destinationLevel});
}

void WebGpuCommandList::copy(const std::uint64_t address, const Image& destination, const std::uint32_t level) {
    commands.emplace_back(BufferCopyCommand{address, getImage(destination), level});
}

void WebGpuCommandList::patch(const std::uint64_t address, const std::span<const std::byte> data) {
    for (std::size_t index = 0; index < data.size();) {
        const std::uint64_t byte = address + index;
        BytePatch bytes{.word = static_cast<std::uint32_t>(byte / 4)};
        for (std::uint64_t lane = byte % 4; lane < 4 && index < data.size(); ++lane, ++index) {
            bytes.mask |= 0xffu << (lane * 8);
            bytes.value |= std::to_integer<std::uint32_t>(data[index]) << (lane * 8);
        }
        commands.emplace_back(PatchCommand{place(std::as_bytes(std::span(&bytes, 1)))});
    }
}

void WebGpuCommandList::upload(const Image& destination, const std::uint32_t level, const std::span<const std::byte> texels) {
    std::shared_ptr<WebGpuImage> to = getImage(destination);
    const FormatInfo info = getFormatInfo(to->format);
    const std::uint32_t width = std::max(to->width >> level, 1u);
    const std::uint32_t rows = (std::max(to->height >> level, 1u) + info.blockExtent - 1) / info.blockExtent;
    const std::size_t rowBytes = texels.size() / rows;
    const std::size_t pitch = getCopyRowPitch(to->format, width);
    //! A buffer-to-texture copy starts at a multiple of the texel block size, and 256 is a multiple of every block size.
    const std::size_t offset = alignUp(uploads.size(), 256);
    uploads.resize(offset + pitch * rows);
    for (std::uint32_t row = 0; row < rows; ++row)
        std::memcpy(uploads.data() + offset + row * pitch, texels.data() + row * rowBytes, rowBytes);
    commands.emplace_back(ImageUploadCommand{std::move(to), level, offset});
}

void WebGpuCommandList::upload(const std::uint64_t address, const std::span<const std::byte> data) {
    if (!check(address >= heapReservedBytes && (address >> 32) < device->heaps.size(), ErrorCode::InvalidArgument,
               "the upload range is not inside a buffer of this device"))
        return;
    const std::uint64_t head = std::min<std::uint64_t>((4 - address % 4) % 4, data.size());
    const std::uint64_t body = (data.size() - head) & ~std::uint64_t{3};
    patch(address, data.first(head));
    if (body != 0) {
        commands.emplace_back(UploadCommand{address + head, uploads.size(), body});
        const std::span<const std::byte> aligned = data.subspan(head, body);
        uploads.insert(uploads.end(), aligned.begin(), aligned.end());
    }
    patch(address + head + body, data.subspan(head + body));
}

void WebGpuCommandList::download(const std::uint64_t address, Readback& readback, const std::size_t bytes) {
    auto& target = static_cast<WebGpuReadback&>(readback);
    const std::uint64_t head = address % 4;
    if (!check(target.device == device, ErrorCode::InvalidArgument, "the readback belongs to another device")
        || !check(isInHeap(*device, address - head), ErrorCode::InvalidArgument, "the download range is not inside a buffer of this device"))
        return;
    commands.emplace_back(DownloadCommand{target.shared_from_this(), address - head, alignUp(head + bytes, 4)});
    target.head = head;
    target.recorded = true;
    readbacks.push_back(target.shared_from_this());
}

void WebGpuCommandList::beginTimestamp(TimestampQuery& query) {
    auto& timestamp = static_cast<WebGpuTimestampQuery&>(query);
    if (!timestamp.querySet)
        return;
    if (!rendering)
        return static_cast<void>(commands.emplace_back(TimestampCommand{timestamp.shared_from_this(), false}));
    auto& begin = std::get<BeginRenderCommand>(commands[renderBegin]);
    begin.beginQuery = timestamp.shared_from_this();
}

void WebGpuCommandList::endTimestamp(TimestampQuery& query) {
    auto& timestamp = static_cast<WebGpuTimestampQuery&>(query);
    if (!timestamp.querySet)
        return;
    if (!rendering)
        return static_cast<void>(commands.emplace_back(TimestampCommand{timestamp.shared_from_this(), true}));
    auto& begin = std::get<BeginRenderCommand>(commands[renderBegin]);
    if (!check(!begin.beginQuery || begin.beginQuery.get() == &timestamp, ErrorCode::Unsupported,
               "a WebGPU render pass writes the timestamps of one query only"))
        return;
    begin.endQuery = timestamp.shared_from_this();
}

void WebGpuCommandList::pushLabel(const std::string_view name) {
    commands.emplace_back(LabelCommand{std::string(name), false});
}

void WebGpuCommandList::popLabel() {
    commands.emplace_back(LabelCommand{{}, true});
}

void WebGpuCommandList::bindGroup(const std::uint32_t index) {
    commands.emplace_back(BindGroupCommand{index, std::static_pointer_cast<const WebGpuBindGroup>(groups[index])});
}

namespace {

const BindingSet allBindings = BindingSet().set();

struct Replayer {
    Replayer(WebGpuDevice& owner, const wgpu::CommandEncoder& commands, std::vector<std::shared_ptr<WebGpuTimestampQuery>>& queries)
        : device(owner), encoder(commands), ended(queries) {}

    WebGpuDevice& device;
    const wgpu::CommandEncoder& encoder;
    std::vector<std::shared_ptr<WebGpuTimestampQuery>>& ended;
    wgpu::ComputePassEncoder compute;
    wgpu::RenderPassEncoder render;
    const BeginRenderCommand* pass = nullptr;
    std::uint64_t indirectSlot = 0;
    std::uint32_t encoderLabels = 0;
    std::uint32_t passLabels = 0;
    bool concurrent = false;
    const void* boundPipeline = nullptr;
    std::uint32_t boundRoot = ~0u;
    const void* boundPools = nullptr;
    std::array<std::shared_ptr<const WebGpuBindGroup>, maxBindGroups> groups;
    std::array<const void*, maxBindGroups> boundGroups{};
    //! The heap that the pass reads indices from; each draw starts at its offset as its first index.
    const void* boundIndices = nullptr;
    Rect boundScissor;
    std::uint32_t boundReference = 0;
    wgpu::BindGroup countGroup;

    template <class Pass>
    void bindPools(Pass& pass, const wgpu::BindGroup& group) {
        if (boundPools == group.Get())
            return;
        boundPools = group.Get();
        pass.SetBindGroup(0, group);
    }

    //! Group 0 holds the pools, group 1 the arguments and groups 2 and 3 the bind groups of the list.
    template <class Pass, class Pipeline>
    void bind(Pass& pass, const Pipeline& pipeline, const wgpu::BindGroup& pools, const wgpu::BindGroup& plain, const std::uint32_t offset) {
        bindPools(pass, pipeline.pools ? pools : plain);
        if (boundPipeline != pipeline.pipeline.Get()) {
            boundPipeline = pipeline.pipeline.Get();
            pass.SetPipeline(pipeline.pipeline);
        }
        bindArguments(pass, offset);
        const auto last = std::ranges::find_last_if(pipeline.layouts, [](const std::shared_ptr<const BindLayout>& layout) { return layout != nullptr; });
        const auto count = static_cast<std::size_t>(last.begin() == pipeline.layouts.end() ? 0 : last.begin() - pipeline.layouts.begin() + 1);
        for (std::size_t index = 0; index < count; ++index) {
            const wgpu::BindGroup& group = pipeline.layouts[index] ? groups[index]->group : device.emptyGroup;
            if (boundGroups[index] == group.Get())
                continue;
            boundGroups[index] = group.Get();
            pass.SetBindGroup(static_cast<std::uint32_t>(argumentGroup + 1 + index), group);
        }
    }

    template <class Pass>
    void bindArguments(Pass& pass, const std::uint32_t offset) {
        if (boundRoot == offset)
            return;
        boundRoot = offset;
        pass.SetBindGroup(argumentGroup, device.argumentGroup, 1, &offset);
    }

    void forgetBindings() {
        boundPipeline = nullptr;
        boundRoot = ~0u;
        boundPools = nullptr;
        boundGroups = {};
    }

    void beginCompute() {
        if (compute)
            return;
        compute = encoder.BeginComputePass();
        forgetBindings();
    }

    void endCompute() {
        if (!compute)
            return;
        compute.End();
        compute = nullptr;
    }

    void resolve(const std::shared_ptr<WebGpuTimestampQuery>& query) {
        if (query->mapping || std::ranges::contains(ended, query))
            return;
        encoder.ResolveQuerySet(query->querySet, timestampBeginSlot, 2, query->resolve, 0);
        encoder.CopyBufferToBuffer(query->resolve, 0, query->readback, 0, 16);
        ended.push_back(query);
    }

    //! WebGPU orders passes and dispatches itself; only the sampled copies of written images wait for a command that samples their pools.
    void settle(const BindingSet& sampled) {
        if (concurrent || !device.hasStaleShadows(sampled))
            return;
        endCompute();
        device.refreshShadows(encoder, sampled);
    }

    std::expected<void, Error> operator()(const DispatchCommand& command) {
        settle(command.pipeline->bindings);
        if (command.indirect != 0) {
            endCompute();
            encoder.CopyBufferToBuffer(device.getBuffer(command.indirect), device.getBufferOffset(command.indirect), device.indirect, indirectSlot, 12);
        }
        beginCompute();
        bind(compute, *command.pipeline, device.computeGroup, device.plainComputeGroup, command.root);
        if (command.indirect != 0) {
            compute.DispatchWorkgroupsIndirect(device.indirect, indirectSlot);
            indirectSlot += indirectSlotBytes;
        } else {
            compute.DispatchWorkgroups(command.groups.x, command.groups.y, command.groups.z);
        }
        device.markWritten(command.pipeline->bindings);
        return {};
    }

    std::expected<void, Error> operator()(const ConcurrentCommand& command) {
        if (command.begin)
            settle(allBindings);
        concurrent = command.begin;
        return {};
    }

    void countDraws(const std::span<const CountJob> jobs) {
        if (!countGroup) {
            std::vector entries{wgpu::BindGroupEntry{.binding = 0, .buffer = device.heaps[0].pages[0]},
                                wgpu::BindGroupEntry{.binding = 1, .buffer = device.heaps[1].pages[0]},
                                wgpu::BindGroupEntry{.binding = 2, .buffer = device.drawScratch}};
            for (std::uint32_t page = 1; page < device.maxPages; ++page)
                entries.push_back({.binding = device.getPageBinding(page, false),
                                   .buffer = page < device.heaps[0].pages.size() ? device.heaps[0].pages[page] : device.missingPages[page - 1]});
            const wgpu::BindGroupDescriptor descriptor{.layout = device.countGroupLayout, .entryCount = entries.size(), .entries = entries.data()};
            countGroup = device.device.CreateBindGroup(&descriptor);
        }
        const wgpu::ComputePassEncoder counter = encoder.BeginComputePass();
        counter.SetPipeline(device.countPipeline);
        counter.SetBindGroup(0, countGroup);
        for (const CountJob& job : jobs) {
            counter.SetBindGroup(argumentGroup, device.argumentGroup, 1, &job.root);
            counter.DispatchWorkgroups((job.maxDraws + 63) / 64);
        }
        counter.End();
    }

    std::expected<void, Error> operator()(const BeginRenderCommand& command) {
        settle(allBindings);
        endCompute();
        if (!command.counts.empty())
            countDraws(command.counts);
        const TextureRegion color = device.getPrimary(*command.color);
        const std::uint32_t level = command.level;
        if (command.depth
            && (std::max(color.texture.GetWidth() >> level, 1u) != command.depth->width || std::max(color.texture.GetHeight() >> level, 1u) != command.depth->height))
            return fail(ErrorCode::Unsupported, "on WebGPU a storage color image cannot share a render pass with a depth image");
        const wgpu::LoadOp load = command.clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
        const auto attachmentOf = [&](WebGpuImage& image, const TextureRegion& region, WebGpuImage* resolve) {
            return wgpu::RenderPassColorAttachment{
                .view = image.viewOf(region, level),
                .resolveTarget = resolve ? resolve->viewOf(device.getPrimary(*resolve)) : wgpu::TextureView(),
                .loadOp = load,
                .storeOp = command.keepColor ? wgpu::StoreOp::Store : wgpu::StoreOp::Discard,
                .clearValue = {command.clearColor.x, command.clearColor.y, command.clearColor.z, command.clearColor.w},
            };
        };
        std::array<wgpu::RenderPassColorAttachment, maxColorTargets> colorAttachments{attachmentOf(*command.color, color, command.resolve.get())};
        for (std::size_t index = 0; index < command.moreColors.size(); ++index) {
            const RenderColor& more = command.moreColors[index];
            colorAttachments[index + 1] = attachmentOf(*more.color, device.getPrimary(*more.color), more.resolve.get());
        }
        const wgpu::StoreOp depthStore = command.keepDepth ? wgpu::StoreOp::Store : wgpu::StoreOp::Discard;
        const wgpu::LoadOp depthLoad = command.loadDepth ? wgpu::LoadOp::Load : load;
        wgpu::RenderPassDepthStencilAttachment depthAttachment;
        if (command.depth)
            depthAttachment.view = command.depth->viewOf(device.getPrimary(*command.depth));
        //! The browser reads the clear value even for a stencil without depth, and it refuses the NaN that marks it unset.
        depthAttachment.depthClearValue = command.clearDepth;
        if (command.depth && hasDepthAspect(command.depth->format)) {
            depthAttachment.depthLoadOp = depthLoad;
            depthAttachment.depthStoreOp = depthStore;
        }
        if (command.depth && getFormatInfo(command.depth->format).stencil) {
            depthAttachment.stencilLoadOp = depthLoad;
            depthAttachment.stencilStoreOp = depthStore;
            depthAttachment.stencilClearValue = command.clearStencil;
        }
        const std::shared_ptr<WebGpuTimestampQuery>& query = command.beginQuery ? command.beginQuery : command.endQuery;
        wgpu::PassTimestampWrites timestamps;
        if (query)
            timestamps = getTimestampWrites(query->querySet, command.beginQuery != nullptr, command.endQuery != nullptr);
        const wgpu::RenderPassDescriptor descriptor{.colorAttachmentCount = command.moreColors.size() + 1,
                                                    .colorAttachments = colorAttachments.data(),
                                                    .depthStencilAttachment = command.depth ? &depthAttachment : nullptr,
                                                    .timestampWrites = query ? &timestamps : nullptr};
        render = encoder.BeginRenderPass(&descriptor);
        forgetBindings();
        //! A new pass starts with no index buffer, the whole target as viewport and scissor, and stencil reference 0.
        boundIndices = nullptr;
        boundScissor = {.width = command.color->widthOf(level), .height = command.color->heightOf(level)};
        boundReference = 0;
        pass = &command;
        return {};
    }

    std::expected<void, Error> operator()(const EndRenderCommand&) {
        for (; passLabels != 0; --passLabels)
            render.PopDebugGroup();
        render.End();
        render = nullptr;
        pass->color->shadowStale = true;
        if (pass->depth)
            pass->depth->shadowStale = true;
        if (pass->resolve)
            pass->resolve->shadowStale = true;
        if (pass->endQuery)
            resolve(pass->endQuery);
        for (const RenderColor& more : pass->moreColors) {
            more.color->shadowStale = true;
            if (more.resolve)
                more.resolve->shadowStale = true;
        }
        pass = nullptr;
        return {};
    }

    std::expected<void, Error> operator()(const ScissorCommand& command) {
        if (command.rect == boundScissor)
            return {};
        boundScissor = command.rect;
        render.SetScissorRect(static_cast<std::uint32_t>(command.rect.x), static_cast<std::uint32_t>(command.rect.y), command.rect.width, command.rect.height);
        return {};
    }

    std::expected<void, Error> operator()(const StencilReferenceCommand& command) {
        if (std::exchange(boundReference, command.reference) == command.reference)
            return {};
        render.SetStencilReference(command.reference);
        return {};
    }

    std::expected<void, Error> operator()(const DrawCommand& command) {
        bind(render, *command.pipeline, device.renderGroup, device.plainRenderGroup, command.root);
        const bool indexed = command.indices != 0;
        //! The indirect arguments count their first index from the bound offset, so an indirect draw binds the heap at its offset.
        const bool direct = command.drawCount == 0;
        const wgpu::Buffer& indices = device.getBuffer(command.indices);
        if (indexed && direct && boundIndices != indices.Get()) {
            render.SetIndexBuffer(indices, wgpu::IndexFormat::Uint32);
            boundIndices = indices.Get();
        }
        if (indexed && !direct) {
            render.SetIndexBuffer(indices, wgpu::IndexFormat::Uint32, device.getBufferOffset(command.indices));
            boundIndices = nullptr;
        }
        if (direct && indexed)
            render.DrawIndexed(command.elementCount, command.instanceCount,
                               static_cast<std::uint32_t>(device.getBufferOffset(command.indices) / sizeof(std::uint32_t)));
        else if (command.drawCount == 0)
            render.Draw(command.elementCount, command.instanceCount);
        const wgpu::Buffer& buffer = command.scratch ? device.drawScratch : device.getBuffer(command.indirect);
        const std::uint64_t indirect = command.scratch ? command.indirect : device.getBufferOffset(command.indirect);
        if (command.drawCount != 0 && device.multiDrawIndirect && command.indices != 0)
            render.MultiDrawIndexedIndirect(buffer, indirect, command.drawCount);
        else if (command.drawCount != 0 && device.multiDrawIndirect)
            render.MultiDrawIndirect(buffer, indirect, command.drawCount);
        if (device.multiDrawIndirect)
            return {};
        const std::uint64_t stride = command.indices != 0 ? sizeof(DrawIndexedArgs) : sizeof(DrawArgs);
        for (std::uint32_t index = 0; index < command.drawCount; ++index)
            if (command.indices != 0)
                render.DrawIndexedIndirect(buffer, indirect + index * stride);
            else
                render.DrawIndirect(buffer, indirect + index * stride);
        return {};
    }

    //! The origins of the regions are in texels of their levels.
    void copyTexels(const TextureRegion& from, const std::uint32_t fromLevel, const TextureRegion& to, const std::uint32_t toLevel, const std::uint32_t width,
                    const std::uint32_t height) const {
        const wgpu::TexelCopyTextureInfo source{.texture = from.texture, .mipLevel = fromLevel, .origin = {from.x, from.y, from.layer}};
        const wgpu::TexelCopyTextureInfo destination{.texture = to.texture, .mipLevel = toLevel, .origin = {to.x, to.y, to.layer}};
        const wgpu::Extent3D size{width, height, 1};
        encoder.CopyTextureToTexture(&source, &destination, &size);
    }

    static TextureRegion atLevel(const TextureRegion& region, const std::uint32_t level) {
        return {region.texture, region.layer, region.x >> level, region.y >> level};
    }

    std::expected<void, Error> operator()(const CopyCommand& command) {
        endCompute();
        const WebGpuImage& from = *command.source;
        WebGpuImage& to = *command.destination;
        const Rect& region = command.region;
        std::uint32_t sourceLevel = command.sourceLevel;
        const std::uint32_t destinationLevel = command.destinationLevel;
        const std::uint32_t width = to.widthOf(destinationLevel);
        const std::uint32_t height = to.heightOf(destinationLevel);
        TextureRegion source = atLevel(device.getPrimary(from), sourceLevel);
        source.x += static_cast<std::uint32_t>(region.x);
        source.y += static_cast<std::uint32_t>(region.y);
        const TextureRegion destination = atLevel(device.getPrimary(to), destinationLevel);
        to.shadowStale = true;
        if (source.texture.Get() == destination.texture.Get() && source.layer == destination.layer && sourceLevel == destinationLevel) {
            const wgpu::TextureDescriptor descriptor{.usage = wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::TextureBinding,
                                                     .size = {region.width, region.height, 1},
                                                     .format = from.nativeFormat};
            const TextureRegion staged{device.device.CreateTexture(&descriptor)};
            copyTexels(source, sourceLevel, staged, 0, region.width, region.height);
            source = staged;
            sourceLevel = 0;
        }
        if (region.width == width && region.height == height && from.format == to.format) {
            copyTexels(source, sourceLevel, destination, destinationLevel, width, height);
            return {};
        }
        std::expected<wgpu::RenderPipeline, Error> pipeline = device.getBlitPipeline(to.nativeFormat);
        if (!pipeline)
            return std::unexpected(std::move(pipeline.error()));
        const auto sourceWidth = static_cast<float>(std::max(source.texture.GetWidth() >> sourceLevel, 1u));
        const auto sourceHeight = static_cast<float>(std::max(source.texture.GetHeight() >> sourceLevel, 1u));
        const std::array transform{static_cast<float>(source.x) / sourceWidth, static_cast<float>(source.y) / sourceHeight,
                                   static_cast<float>(region.width) / sourceWidth, static_cast<float>(region.height) / sourceHeight};
        const wgpu::BufferDescriptor transformDescriptor{.usage = wgpu::BufferUsage::Uniform, .size = sizeof(transform), .mappedAtCreation = true};
        const wgpu::Buffer transformBuffer = device.device.CreateBuffer(&transformDescriptor);
        std::memcpy(transformBuffer.GetMappedRange(), transform.data(), sizeof(transform));
        transformBuffer.Unmap();
        const std::array entries{wgpu::BindGroupEntry{.binding = 0, .textureView = from.viewOf(source, sourceLevel)},
                                 wgpu::BindGroupEntry{.binding = 1, .sampler = device.blitSampler},
                                 wgpu::BindGroupEntry{.binding = 2, .buffer = transformBuffer}};
        const wgpu::BindGroupDescriptor groupDescriptor{.layout = device.blitGroupLayout, .entryCount = entries.size(), .entries = entries.data()};
        const wgpu::BindGroup group = device.device.CreateBindGroup(&groupDescriptor);
        const wgpu::RenderPassColorAttachment attachment{
            .view = to.viewOf(destination, destinationLevel), .loadOp = wgpu::LoadOp::Load, .storeOp = wgpu::StoreOp::Store};
        const wgpu::RenderPassDescriptor descriptor{.colorAttachmentCount = 1, .colorAttachments = &attachment};
        const wgpu::RenderPassEncoder blit = encoder.BeginRenderPass(&descriptor);
        blit.SetPipeline(*pipeline);
        blit.SetBindGroup(0, group);
        blit.SetViewport(static_cast<float>(destination.x), static_cast<float>(destination.y), static_cast<float>(width), static_cast<float>(height), 0, 1);
        blit.SetScissorRect(destination.x, destination.y, width, height);
        blit.Draw(3);
        blit.End();
        return {};
    }

    //! The rows of the level start at multiples of getCopyRowPitch from offset; firstRow and rowCount pick block rows of the level.
    void copyToImage(const wgpu::Buffer& buffer, const std::uint64_t offset, const WebGpuImage& to, const std::uint32_t level, const std::uint32_t firstRow = 0,
                     std::uint32_t rowCount = 0) {
        endCompute();
        if (level >= to.mipLevels)
            return;
        const FormatInfo info = getFormatInfo(to.format);
        const std::uint32_t width = std::max(to.width >> level, 1u);
        const std::uint32_t height = std::max(to.height >> level, 1u);
        const std::uint32_t columns = (width + info.blockExtent - 1) / info.blockExtent;
        if (rowCount == 0)
            rowCount = (height + info.blockExtent - 1) / info.blockExtent;
        const wgpu::TexelCopyBufferInfo source{.layout = {.offset = offset, .bytesPerRow = getCopyRowPitch(to.format, width), .rowsPerImage = rowCount},
                                               .buffer = buffer};
        const wgpu::Extent3D extent{columns * info.blockExtent, rowCount * info.blockExtent, 1};
        std::vector<TextureRegion> regions;
        if (level < to.getPrimaryLevels())
            regions.push_back(device.getPrimary(to));
        if (to.isShadowed() && level < to.sampled.levels)
            regions.push_back(device.getSampled(to));
        for (const TextureRegion& region : regions) {
            const wgpu::TexelCopyTextureInfo target{
                .texture = region.texture, .mipLevel = level, .origin = {region.x >> level, (region.y >> level) + firstRow * info.blockExtent, region.layer}};
            encoder.CopyBufferToTexture(&source, &target, &extent);
        }
    }

    //! A level that crosses a page copies the rows of each page, and a row that crosses a page goes through the row scratch buffer.
    std::expected<void, Error> operator()(const BufferCopyCommand& command) {
        const WebGpuImage& to = *command.destination;
        const FormatInfo info = getFormatInfo(to.format);
        const std::uint32_t width = std::max(to.width >> command.level, 1u);
        const std::uint32_t rows = (std::max(to.height >> command.level, 1u) + info.blockExtent - 1) / info.blockExtent;
        const std::uint64_t pitch = getCopyRowPitch(to.format, width);
        const std::uint64_t rowBytes = alignUp(std::uint64_t{(width + info.blockExtent - 1) / info.blockExtent} * info.blockBytes, 4);
        for (std::uint32_t row = 0; row < rows;) {
            const std::uint64_t address = command.address + row * pitch;
            const std::uint64_t room = device.getPageBytes() - device.getBufferOffset(address);
            const std::uint32_t fitting = room < rowBytes ? 0 : static_cast<std::uint32_t>(std::min<std::uint64_t>((room - rowBytes) / pitch + 1, rows - row));
            if (fitting != 0) {
                copyToImage(device.getBuffer(address), device.getBufferOffset(address), to, command.level, row, fitting);
                row += fitting;
                continue;
            }
            device.forEachPage(address, rowBytes, [&](const wgpu::Buffer& buffer, const std::uint64_t at, const std::uint64_t part, const std::uint64_t bytes) {
                encoder.CopyBufferToBuffer(buffer, at, device.rowScratch, part, bytes);
            });
            copyToImage(device.rowScratch, 0, to, command.level, row, 1);
            ++row;
        }
        return {};
    }

    std::expected<void, Error> operator()(const ImageUploadCommand& command) {
        copyToImage(device.staging, command.stagingOffset, *command.destination, command.level);
        return {};
    }

    std::expected<void, Error> operator()(const UploadCommand& command) {
        endCompute();
        device.forEachPage(command.address, command.size, [&](const wgpu::Buffer& buffer, const std::uint64_t at, const std::uint64_t part, const std::uint64_t bytes) {
            encoder.CopyBufferToBuffer(device.staging, command.stagingOffset + part, buffer, at, bytes);
        });
        return {};
    }

    std::expected<void, Error> operator()(const DownloadCommand& command) {
        endCompute();
        device.forEachPage(command.address, command.size, [&](const wgpu::Buffer& buffer, const std::uint64_t at, const std::uint64_t part, const std::uint64_t bytes) {
            encoder.CopyBufferToBuffer(buffer, at, command.readback->buffer, part, bytes);
        });
        return {};
    }

    std::expected<void, Error> operator()(const BindGroupCommand& command) {
        groups[command.index] = command.group;
        return {};
    }

    std::expected<void, Error> operator()(const PatchCommand& command) {
        beginCompute();
        bindPools(compute, device.computeGroup);
        if (boundPipeline != device.patchPipeline.Get()) {
            boundPipeline = device.patchPipeline.Get();
            compute.SetPipeline(device.patchPipeline);
        }
        bindArguments(compute, command.root);
        compute.DispatchWorkgroups(1);
        return {};
    }

    std::expected<void, Error> operator()(const TimestampCommand& command) {
        endCompute();
        const wgpu::PassTimestampWrites timestamps = getTimestampWrites(command.query->querySet, !command.end, command.end);
        const wgpu::ComputePassDescriptor descriptor{.timestampWrites = &timestamps};
        encoder.BeginComputePass(&descriptor).End();
        if (command.end)
            resolve(command.query);
        return {};
    }

    std::expected<void, Error> operator()(const LabelCommand& command) {
        const wgpu::StringView name(command.name.data(), command.name.size());
        if (render && !command.pop) {
            render.PushDebugGroup(name);
            ++passLabels;
        } else if (render) {
            if (passLabels != 0) {
                render.PopDebugGroup();
                --passLabels;
            }
        } else if (!command.pop) {
            endCompute();
            encoder.PushDebugGroup(name);
            ++encoderLabels;
        } else if (encoderLabels != 0) {
            endCompute();
            encoder.PopDebugGroup();
            --encoderLabels;
        }
        return {};
    }

    void finish() {
        endCompute();
        for (; encoderLabels != 0; --encoderLabels)
            encoder.PopDebugGroup();
        device.refreshShadows(encoder, allBindings);
    }
};

}

std::expected<void, Error> WebGpuDevice::replay(const WebGpuCommandList& list, const wgpu::CommandEncoder& encoder,
                                                std::vector<std::shared_ptr<WebGpuTimestampQuery>>& ended) {
    updateBindGroups();
    for (const RecordedCommand& command : list.commands) {
        if (const auto* begin = std::get_if<BeginRenderCommand>(&command)) {
            lendSurface(*begin->color);
            if (begin->resolve)
                lendSurface(*begin->resolve);
            for (const RenderColor& more : begin->moreColors) {
                lendSurface(*more.color);
                if (more.resolve)
                    lendSurface(*more.resolve);
            }
        }
        if (const auto* copy = std::get_if<CopyCommand>(&command))
            lendSurface(*copy->destination);
    }
    Replayer replayer(*this, encoder, ended);
    for (const RecordedCommand& command : list.commands)
        if (std::expected<void, Error> replayed = std::visit(replayer, command); !replayed)
            return replayed;
    replayer.finish();
    return {};
}

}

}
