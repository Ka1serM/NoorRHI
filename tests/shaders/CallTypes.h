#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace CallTypes {

using namespace NoorRHI;

struct Arguments {
    Ptr<uint> result;
    uint width;
};

struct Payload {
    uint value;
    uint row;
};

}
