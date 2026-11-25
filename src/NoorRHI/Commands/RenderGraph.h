#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRHI/Resources/Image.h"

namespace NoorRHI {

template <class T>
struct IsGraphResource : std::false_type {};
template <>
struct IsGraphResource<Image> : std::true_type {};
template <class T>
struct IsGraphResource<Buffer<T>> : std::true_type {};

template <class T>
concept GraphResource = IsGraphResource<T>::value;

enum class Access : std::uint8_t { Read, Write, WriteConcurrent };

class RenderGraph;

class RenderPass {
public:
    template <GraphResource Resource>
    RenderPass& reads(const Resource& resource) {
        return use(&resource, Access::Read);
    }
    template <GraphResource Resource>
    RenderPass& writes(const Resource& resource) {
        return use(&resource, Access::Write);
    }
    //! Passes that write one resource concurrently share a batch: their writes are atomic or touch disjoint parts.
    template <GraphResource Resource>
    RenderPass& writesConcurrently(const Resource& resource) {
        return use(&resource, Access::WriteConcurrent);
    }
    RenderPass& serial();
    RenderPass& executes(std::function<void(CommandList&)> commands);

private:
    friend class RenderGraph;
    RenderPass(RenderGraph& graph, std::uint32_t index) : graph(&graph), index(index) {}
    RenderPass& use(const void* resource, Access access);

    RenderGraph* graph;
    std::uint32_t index;
};

class RenderGraph {
public:
    RenderPass addPass(std::string_view name);
    void record(CommandList& list);
    std::uint32_t getBatchCount() const { return batchCount; }

private:
    friend class RenderPass;

    struct Use {
        const void* resource;
        Access access;
    };
    struct Pass {
        std::string name;
        std::vector<Use> uses;
        std::function<void(CommandList&)> commands;
        bool serial = false;
    };

    std::vector<std::uint32_t> schedule() const;

    std::vector<Pass> passes;
    std::uint32_t batchCount = 0;
};

}
