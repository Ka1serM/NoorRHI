#include "Motion.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void motionQueryMain(uint3 id : SV_DispatchThreadID) {
    const Motion::Arguments arguments = rootArguments<Motion::Arguments>();
    if (id.x >= arguments.width || id.y >= arguments.times)
        return;
    RayDesc ray;
    ray.Origin = float3(arguments.startX + (float(id.x) + 0.5f) * arguments.stepX, arguments.startY, 1.0f);
    ray.Direction = float3(0.0f, 0.0f, -1.0f);
    ray.TMin = 0.001f;
    ray.TMax = 10.0f;
    RayHit hit;
    uint value = 0u;
    if (traceRayInline(arguments.scene, RAY_FLAG_NONE, 0xff, ray, float(id.y) / float(arguments.times - 1), hit))
        value = (hit.instanceId + 1u) | (hit.frontFace ? 0x100u : 0u) | (abs(hit.t - 1.0f) > 1e-3f ? 0x200u : 0u);
    arguments.result[id.y * arguments.width + id.x] = value;
}
