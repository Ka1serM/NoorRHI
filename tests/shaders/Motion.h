#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace Motion {

using namespace NoorRHI;

struct Arguments {
    Ptr<uint> result;
    AccelerationStructureHandle scene;
    float startX;
    float startY;
    float stepX;
    uint width;
    uint times;
};

}
