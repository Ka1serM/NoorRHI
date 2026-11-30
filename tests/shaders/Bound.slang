#include "BindGroup.h"

ParameterBlock<BindGroupTest::Surface> surface;
ParameterBlock<BindGroupTest::Lookup> lookup;

[shader("vertex")]
float4 vertMain(uint index : SV_VertexID) : SV_Position {
    const float2 corner = float2(float((index << 1u) & 2u), float(index & 2u));
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

float4 readGroups(float4 position, float2 targetSize, float alpha) {
    const int3 texel = int3(int2(position.xy) % 2, 0);
    const float4 color = surface.color.Sample(surface.sampler, position.xy / targetSize);
    const float id = float(lookup.ids.Load(texel).x) / 255.0;
    return float4(color.r, id, lookup.depth.Load(texel), alpha);
}

[shader("fragment")]
float4 fragMain(float4 position : SV_Position) : SV_Target0 {
    const BindGroupTest::Arguments arguments = rootArguments<BindGroupTest::Arguments>();
    return readGroups(position, arguments.targetSize, arguments.alpha);
}

[shader("fragment")]
float4 tintMain(float4 position : SV_Position) : SV_Target0 {
    const BindGroupTest::TintArguments arguments = rootArguments<BindGroupTest::TintArguments>();
    return readGroups(position, arguments.targetSize, arguments.tint.Sample(arguments.tintSampler, position.xy / arguments.targetSize).a);
}
