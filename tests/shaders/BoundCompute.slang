#include "BindGroup.h"

ParameterBlock<BindGroupTest::Lookup> lookup;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const BindGroupTest::ComputeArguments arguments = rootArguments<BindGroupTest::ComputeArguments>();
    if (id.x >= arguments.size || id.y >= arguments.size)
        return;
    const int3 texel = int3(id.xy, 0);
    arguments.result[id.y * arguments.size + id.x] = lookup.ids.Load(texel).x + uint(lookup.depth.Load(texel) * 1000.0);
}
