#include <cstdint>
#include <numeric>
#include <vector>

#include "Add.h"
#include "Add.slang.h"
#include "NoorRHI/Commands/RenderGraph.h"
#include "Test.h"

using namespace NoorRHI;

TEST_CASE("a render graph runs independent passes in one batch and orders dependent ones") {
    Device* device = Test::getDevice();
    REQUIRE(device);
    constexpr std::uint32_t count = 4096;
    std::vector<float> initial(count);
    std::vector<float> ones(count, 1.0f);
    std::iota(initial.begin(), initial.end(), 0.0f);
    Buffer<float> a;
    Buffer<float> b;
    Buffer<float> sum;
    Buffer<float> chain;
    Buffer<float> twice;
    Buffer<float> last;
    for (Buffer<float>* buffer : {&a, &b, &sum, &chain, &twice, &last})
        REQUIRE_OK(buffer->open(*device, count));
    REQUIRE_OK(a.upload(initial));
    REQUIRE_OK(b.upload(ones));
    ComputePipeline pipeline;
    REQUIRE_OK(pipeline.open(*device, Add::main));
    const auto add = [&](const Buffer<float>& left, const Buffer<float>& right, const Buffer<float>& result) {
        return [&pipeline, l = left.getPtr(), r = right.getPtr(), o = result.getPtr()](CommandList& list) {
            list.dispatch(pipeline, {count}, Add::Arguments{l, r, o, count});
        };
    };

    RenderGraph graph;
    graph.addPass("sum").reads(a).reads(b).writes(sum).executes(add(a, b, sum));
    graph.addPass("chain").reads(sum).reads(b).writes(chain).executes(add(sum, b, chain));
    graph.addPass("twice").reads(a).writes(twice).executes(add(a, a, twice));
    graph.addPass("overwrite").reads(b).writes(a).executes(add(b, b, a));
    graph.addPass("last").reads(a).reads(chain).writes(last).executes(add(a, chain, last));
    CommandList list(*device);
    graph.record(list);
    CHECK(graph.getBatchCount() == 3);
    REQUIRE_OK(Test::execute(*device, std::move(list)));

    std::vector<float> values(count);
    REQUIRE_OK(last.download(values));
    for (std::uint32_t index = 0; index < count; ++index)
        REQUIRE(values[index] == 2.0f + initial[index] + 2.0f);
    REQUIRE_OK(twice.download(values));
    for (std::uint32_t index = 0; index < count; ++index)
        REQUIRE(values[index] == 2.0f * initial[index]);
}

TEST_CASE("render graph passes that write one buffer concurrently share a batch until a pass reads it") {
    RenderGraph graph;
    Buffer<float> shared;
    Buffer<float> other;
    graph.addPass("first").writesConcurrently(shared);
    graph.addPass("second").writesConcurrently(shared);
    graph.addPass("read").reads(shared).writes(other);
    graph.addPass("third").writesConcurrently(shared);
    Device* device = Test::getDevice();
    REQUIRE(device);
    CommandList list(*device);
    graph.record(list);
    CHECK(graph.getBatchCount() == 3);
}
