#include "NoorRHI/Commands/RenderGraph.h"

#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace NoorRHI {

namespace {

struct Timeline {
    int write = -1;
    int read = -1;
    int groupFloor = -1;
    bool group = false;
};

int earliestBatch(const Timeline& timeline, const Access access) {
    if (access == Access::Read)
        return timeline.write + 1;
    if (access == Access::WriteConcurrent && timeline.group)
        return timeline.groupFloor;
    return std::max(timeline.write, timeline.read) + 1;
}

void advance(Timeline& timeline, const Access access, const int batch) {
    if (access == Access::Read) {
        timeline.read = std::max(timeline.read, batch);
        timeline.group = false;
        return;
    }
    if (access == Access::Write) {
        timeline = {.write = batch};
        return;
    }
    if (!timeline.group)
        timeline = {.write = timeline.write, .groupFloor = std::max(timeline.write, timeline.read) + 1, .group = true};
    timeline.write = std::max(timeline.write, batch);
}

}

RenderPass& RenderPass::use(const void* resource, const Access access) {
    graph->passes[index].uses.push_back({resource, access});
    return *this;
}

RenderPass& RenderPass::serial() {
    graph->passes[index].serial = true;
    return *this;
}

RenderPass& RenderPass::executes(std::function<void(CommandList&)> commands) {
    graph->passes[index].commands = std::move(commands);
    return *this;
}

RenderPass RenderGraph::addPass(const std::string_view name) {
    passes.push_back({.name = std::string(name), .uses = {}, .commands = {}});
    return {*this, static_cast<std::uint32_t>(passes.size() - 1)};
}

std::vector<std::uint32_t> RenderGraph::schedule() const {
    std::unordered_map<const void*, Timeline> timelines;
    timelines.reserve(passes.size() * 4);
    std::vector<std::uint32_t> batches(passes.size());
    for (std::size_t index = 0; index < passes.size(); ++index) {
        int batch = 0;
        for (const Use& use : passes[index].uses)
            batch = std::max(batch, earliestBatch(timelines[use.resource], use.access));
        for (const Use& use : passes[index].uses)
            advance(timelines[use.resource], use.access, batch);
        batches[index] = static_cast<std::uint32_t>(batch);
    }
    return batches;
}

void RenderGraph::record(CommandList& list) {
    const std::vector<std::uint32_t> batches = schedule();
    std::vector<std::uint32_t> order(passes.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::stable_sort(order, {}, [&batches](const std::uint32_t index) { return batches[index]; });
    const auto run = [&](Pass& pass) {
        if (!pass.commands)
            return;
        list.pushLabel(pass.name);
        pass.commands(list);
        list.popLabel();
    };
    batchCount = 0;
    for (auto begin = order.begin(); begin != order.end(); ++batchCount) {
        const std::uint32_t batch = batches[*begin];
        const auto end = std::find_if(begin, order.end(), [&](const std::uint32_t index) { return batches[index] != batch; });
        const auto concurrent = std::count_if(begin, end, [this](const std::uint32_t index) { return !passes[index].serial; });
        if (concurrent > 1)
            list.beginConcurrent();
        for (auto it = begin; it != end; ++it)
            if (!passes[*it].serial)
                run(passes[*it]);
        if (concurrent > 1)
            list.endConcurrent();
        for (auto it = begin; it != end; ++it)
            if (passes[*it].serial)
                run(passes[*it]);
        begin = end;
    }
    passes.clear();
}

}
