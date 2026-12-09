#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace Volume {

using namespace NoorRHI;

//! Writes the target with storage writes, then samples the source at the points into the results.
struct Arguments {
    StorageTexture3DHandle target;
    Texture3DHandle source;
    SamplerHandle sampler;
    uint side;
    Ptr<float4> points;
    Ptr<float> results;
    uint count;
    uint pad;
};

}
