#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace BindGroupTest {

using namespace NoorRHI;

struct Surface {
    Texture color;
    TextureSampler sampler;
};

struct Lookup {
    UintTexture ids;
    DepthTexture depth;
};

struct Arguments {
    float2 targetSize;
    float alpha;
};

struct TintArguments {
    TextureHandle tint;
    SamplerHandle tintSampler;
    float2 targetSize;
};

struct ComputeArguments {
    Ptr<uint> result;
    uint size;
};

}
