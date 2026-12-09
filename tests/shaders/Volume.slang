#include "Volume.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void write(uint3 id : SV_DispatchThreadID) {
    const Volume::Arguments arguments = rootArguments<Volume::Arguments>();
    const uint side = arguments.side;
    if (id.x >= side * side * side)
        return;
    const uint3 voxel = uint3(id.x % side, id.x / side % side, id.x / (side * side));
    arguments.target[voxel] = float4(float3(voxel) / 255.0, 1.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sample(uint3 id : SV_DispatchThreadID) {
    const Volume::Arguments arguments = rootArguments<Volume::Arguments>();
    if (id.x >= arguments.count)
        return;
    arguments.results[id.x] = arguments.source.SampleLevel(arguments.sampler, arguments.points[id.x].xyz, 0.0).x;
}
