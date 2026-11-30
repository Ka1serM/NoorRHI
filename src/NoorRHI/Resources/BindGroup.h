#pragma once

#include <array>
#include <bit>
#include <expected>
#include <memory>
#include <span>
#include <type_traits>

#include "NoorRHI/Core/Bindings.h"
#include "NoorRHI/Core/Error.h"

namespace NoorRHI {

class Device;
namespace Backend {
struct Access;
struct BindGroup;
}

template <class T>
concept BindingStruct = std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(Binding) == 0 && alignof(T) == alignof(Binding);

//! The images and samplers of a struct of Texture, UintTexture, DepthTexture and TextureSampler fields, which a shader declares as ParameterBlock<T>.
class BindGroup {
public:
    template <BindingStruct Bindings>
    [[nodiscard]] std::expected<void, Error> open(Device& device, const Bindings& bindings) {
        const auto fields = std::bit_cast<std::array<Binding, sizeof(Bindings) / sizeof(Binding)>>(bindings);
        return openBindings(device, fields);
    }

    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;

    std::expected<void, Error> openBindings(Device& device, std::span<const Binding> bindings);

    std::shared_ptr<Backend::BindGroup> backend;
};

}
