#include "Add.h"

//! Two switches with ids 0 and 2; no constant has id 1, so a mask with bit 1 must still open.
[vk::constant_id(0)] const bool doubleSecond = false;
[vk::constant_id(2)] const bool negate = false;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const Add::Arguments arguments = rootArguments<Add::Arguments>();
    if (id.x >= arguments.count)
        return;
    float value = arguments.a[id.x] + (doubleSecond ? 2.0 : 1.0) * arguments.b[id.x];
    if (negate)
        value = -value;
    arguments.result[id.x] = value;
}
