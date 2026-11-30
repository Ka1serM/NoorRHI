#pragma once

#include <cstddef>
#include <cstdint>

namespace NoorRHI {

class Image;
class Sampler;

inline constexpr std::size_t maxBindGroups = 2;
//! WebGPU gives each stage 16 sampled textures and 16 samplers, which the two groups of a pipeline share.
inline constexpr std::size_t maxGroupBindings = 16;

enum class BindingKind : std::uint8_t { Texture = 1, UintTexture, DepthTexture, Sampler };

//! The fields of a bind group struct, in the order of the struct; Slang reads the same struct as a ParameterBlock.
struct Binding {
    BindingKind kind{};
    const void* resource = nullptr;
};

struct Texture : Binding {
    constexpr Texture() : Binding{BindingKind::Texture} {}
    Texture(const Image& image) : Binding{BindingKind::Texture, &image} {}
};

struct UintTexture : Binding {
    constexpr UintTexture() : Binding{BindingKind::UintTexture} {}
    UintTexture(const Image& image) : Binding{BindingKind::UintTexture, &image} {}
};

//! One float channel that a shader loads or samples without filtering, such as depth or R32Float.
struct DepthTexture : Binding {
    constexpr DepthTexture() : Binding{BindingKind::DepthTexture} {}
    DepthTexture(const Image& image) : Binding{BindingKind::DepthTexture, &image} {}
};

struct TextureSampler : Binding {
    constexpr TextureSampler() : Binding{BindingKind::Sampler} {}
    TextureSampler(const Sampler& sampler) : Binding{BindingKind::Sampler, &sampler} {}
};

}
