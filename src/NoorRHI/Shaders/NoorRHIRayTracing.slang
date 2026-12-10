public struct AccelerationStructureHandle {
    public uint low;
    public uint high;
}

public struct RayHit {
    public float t;
    public float2 barycentrics;
    public uint instanceIndex;
    public uint instanceId;
    public uint primitiveIndex;
    public uint geometryIndex;
    public bool frontFace;
}

public struct RayCandidate {
    public float t;
    public float2 barycentrics;
    public uint instanceIndex;
    public uint instanceId;
    public uint primitiveIndex;
    public uint geometryIndex;
    public bool frontFace;
    public float3 objectRayOrigin;
    public float3 objectRayDirection;
}

public enum HitVerdict : uint {
    Ignore = 0,
    Accept = 1,
    AcceptAndEnd = 2,
}

//! Called for non-opaque triangle candidates only, in no fixed order. On the software path a filter must not trace rays, because all traversals share one stack.
public interface IHitFilter {
    [mutating] HitVerdict filter(RayCandidate candidate);
}

//! M = T * R * S with S upper triangular: scale holds S xx, xy, xz, yy and shear holds S yz, zz.
public struct MotionKey {
    public float4 scale;
    public float4 shear;
    public float4 rotation;
    public float4 translation;
}

Ptr<T> noorrhi_pointer_at<T>(uint2 address) {
    Ptr<T> pointer;
    pointer.low = address.x;
    pointer.high = address.y;
    return pointer;
}

float4 noorrhi_slerp(float4 a, float4 b, float f) {
    const float cosine = min(dot(a, b), 1.0);
    float wa = 1.0 - f;
    float wb = f;
    if (cosine < 0.9995) {
        const float angle = acos(cosine);
        wa = sin(wa * angle) / sin(angle);
        wb = sin(wb * angle) / sin(angle);
    }
    return normalize(a * wa + b * wb);
}

float3x4 noorrhi_compose(float4 scale, float4 shear, float4 q, float3 translation) {
    const float3x3 rotation = float3x3(1.0 - 2.0 * (q.y * q.y + q.z * q.z), 2.0 * (q.x * q.y - q.z * q.w), 2.0 * (q.x * q.z + q.y * q.w),
                                       2.0 * (q.x * q.y + q.z * q.w), 1.0 - 2.0 * (q.x * q.x + q.z * q.z), 2.0 * (q.y * q.z - q.x * q.w),
                                       2.0 * (q.x * q.z - q.y * q.w), 2.0 * (q.y * q.z + q.x * q.w), 1.0 - 2.0 * (q.x * q.x + q.y * q.y));
    const float3x3 upper = float3x3(scale.x, scale.y, scale.z, 0.0, scale.w, shear.x, 0.0, 0.0, shear.y);
    const float3x3 linear = mul(rotation, upper);
    return float3x4(float4(linear[0], translation.x), float4(linear[1], translation.y), float4(linear[2], translation.z));
}

//! Keys spread evenly over [0, 1]; neighbor keys blend scale, shear and translation linearly and rotation spherically, as makeMotionKeys expects.
public float3x4 interpolateMotion(Ptr<MotionKey> keys, uint count, float time) {
    if (count == 1) {
        const MotionKey key = keys[0];
        return noorrhi_compose(key.scale, key.shear, key.rotation, key.translation.xyz);
    }
    const float position = saturate(time) * float(count - 1);
    const uint segment = min(uint(position), count - 2);
    const float f = position - float(segment);
    const MotionKey a = keys[segment];
    const MotionKey b = keys[segment + 1];
    return noorrhi_compose(lerp(a.scale, b.scale, f), lerp(a.shear, b.shear, f), noorrhi_slerp(a.rotation, b.rotation, f),
                           lerp(a.translation.xyz, b.translation.xyz, f));
}

public float3x4 invertAffine(float3x4 transform) {
    const float3 row0 = transform[0].xyz;
    const float3 row1 = transform[1].xyz;
    const float3 row2 = transform[2].xyz;
    const float3 cofactor0 = cross(row1, row2);
    const float3 cofactor1 = cross(row2, row0);
    const float3 cofactor2 = cross(row0, row1);
    const float3x3 inverse = transpose(float3x3(cofactor0, cofactor1, cofactor2)) / dot(row0, cofactor0);
    const float3 translation = -mul(inverse, float3(transform[0].w, transform[1].w, transform[2].w));
    return float3x4(float4(inverse[0], translation.x), float4(inverse[1], translation.y), float4(inverse[2], translation.z));
}

static const uint noorrhi_flag_cull_disable = 1;
static const uint noorrhi_flag_counter_clockwise = 2;
static const uint noorrhi_flag_force_opaque = 4;
static const uint noorrhi_flag_force_no_opaque = 8;

struct NoorRHIDeformedHit {
    float t;
    float2 barycentrics;
    bool frontFace;
    bool opaque;
}

float3 noorrhi_deformed_vertex(Ptr<float> positions, uint4 layout, uint vertex, uint key, float f) {
    const Ptr<float> first = positions + (key * layout.y + vertex * layout.x);
    const Ptr<float> second = first + layout.y;
    return lerp(float3(first[0], first[1], first[2]), float3(second[0], second[1], second[2]), f);
}

//! A deform table holds the geometry and key counts and the packed copy, then per geometry the positions and indices addresses, then the vertex and key
//! strides in words, the opacity and the first triangle in the packed copy; a BLAS without a packed copy reads the indexed positions.
bool noorrhi_intersect_deformed(Ptr<uint4> deform, uint geometry, uint primitive, float time, float3 origin, float3 direction, float tMin, float tMax,
                                uint flags, uint instanceFlags, out NoorRHIDeformedHit hit) {
    hit = {};
    const uint4 header = deform[0];
    const uint keyCount = header.y;
    const uint4 layout = deform[2 + geometry * 2];
    const float position = saturate(time) * float(keyCount - 1);
    const uint key = min(uint(position), keyCount - 2);
    const float f = position - float(key);
    float3 vertex;
    float3 edge1;
    float3 edge2;
    if ((header.z | header.w) != 0) {
        const Ptr<float4> packed = noorrhi_pointer_at<float4>(header.zw) + ((layout.w + primitive) * keyCount + key) * 3;
        const float4 near0 = packed[0];
        const float4 near1 = packed[1];
        const float near2 = packed[2].x;
        const float4 far0 = packed[3];
        const float4 far1 = packed[4];
        const float far2 = packed[5].x;
        const float4 first = lerp(near0, far0, f);
        const float4 second = lerp(near1, far1, f);
        vertex = first.xyz;
        edge1 = float3(first.w, second.xy);
        edge2 = float3(second.zw, lerp(near2, far2, f));
    } else {
        const uint4 buffers = deform[1 + geometry * 2];
        const Ptr<uint> indices = noorrhi_pointer_at<uint>(buffers.zw) + primitive * 3;
        const Ptr<float> positions = noorrhi_pointer_at<float>(buffers.xy);
        vertex = noorrhi_deformed_vertex(positions, layout, indices[0], key, f);
        edge1 = noorrhi_deformed_vertex(positions, layout, indices[1], key, f) - vertex;
        edge2 = noorrhi_deformed_vertex(positions, layout, indices[2], key, f) - vertex;
    }
    const float3 p = cross(direction, edge2);
    const float determinant = dot(edge1, p);
    if (determinant == 0.0)
        return false;
    const float reciprocal = 1.0 / determinant;
    const float3 s = origin - vertex;
    const float u = dot(s, p) * reciprocal;
    if (u < 0.0 || u > 1.0)
        return false;
    const float3 q = cross(s, edge1);
    const float v = dot(direction, q) * reciprocal;
    if (v < 0.0 || u + v > 1.0)
        return false;
    const float t = dot(edge2, q) * reciprocal;
    if (t < tMin || t > tMax)
        return false;
    const bool frontFace = (determinant > 0.0) != ((instanceFlags & noorrhi_flag_counter_clockwise) != 0);
    if ((instanceFlags & noorrhi_flag_cull_disable) == 0) {
        if ((flags & RAY_FLAG_CULL_BACK_FACING_TRIANGLES) != 0 && !frontFace)
            return false;
        if ((flags & RAY_FLAG_CULL_FRONT_FACING_TRIANGLES) != 0 && frontFace)
            return false;
    }
    bool opaque = layout.z != 0;
    if ((instanceFlags & noorrhi_flag_force_opaque) != 0)
        opaque = true;
    if ((instanceFlags & noorrhi_flag_force_no_opaque) != 0)
        opaque = false;
    if ((flags & RAY_FLAG_FORCE_OPAQUE) != 0)
        opaque = true;
    if ((flags & RAY_FLAG_FORCE_NON_OPAQUE) != 0)
        opaque = false;
    if ((flags & RAY_FLAG_CULL_OPAQUE) != 0 && opaque)
        return false;
    if ((flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 && !opaque)
        return false;
    hit.t = t;
    hit.barycentrics = float2(u, v);
    hit.frontFace = frontFace;
    hit.opaque = opaque;
    return true;
}

#if !defined(NOORRHI_RAYTRACING_FALLBACK)

RaytracingAccelerationStructure noorrhi_scene(AccelerationStructureHandle scene) {
    return RaytracingAccelerationStructure(uint64_t(scene.low) | uint64_t(scene.high) << 32);
}

struct NoorRHIAcceptAllHits : IHitFilter {
    [mutating] HitVerdict filter(RayCandidate candidate) { return HitVerdict.Accept; }
}

public bool traceRayInline<F : IHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, inout F filter, out RayHit hit) {
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(noorrhi_scene(scene), flags, mask, ray);
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
            continue;
        RayCandidate candidate;
        candidate.t = query.CandidateTriangleRayT();
        candidate.barycentrics = query.CandidateTriangleBarycentrics();
        candidate.instanceIndex = query.CandidateInstanceIndex();
        candidate.instanceId = query.CandidateInstanceID();
        candidate.primitiveIndex = query.CandidatePrimitiveIndex();
        candidate.geometryIndex = query.CandidateGeometryIndex();
        candidate.frontFace = query.CandidateTriangleFrontFace();
        candidate.objectRayOrigin = query.CandidateObjectRayOrigin();
        candidate.objectRayDirection = query.CandidateObjectRayDirection();
        const HitVerdict verdict = filter.filter(candidate);
        if (verdict == HitVerdict.Ignore)
            continue;
        query.CommitNonOpaqueTriangleHit();
        if (verdict == HitVerdict.AcceptAndEnd)
            query.Abort();
    }
    hit = {};
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return false;
    hit.t = query.CommittedRayT();
    hit.barycentrics = query.CommittedTriangleBarycentrics();
    hit.instanceIndex = query.CommittedInstanceIndex();
    hit.instanceId = query.CommittedInstanceID();
    hit.primitiveIndex = query.CommittedPrimitiveIndex();
    hit.geometryIndex = query.CommittedGeometryIndex();
    hit.frontFace = query.CommittedTriangleFrontFace();
    return true;
}

public bool traceRayInline(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, out RayHit hit) {
    NoorRHIAcceptAllHits filter;
    return traceRayInline(scene, flags, mask, ray, filter, hit);
}

//! A hardware TLAS keeps the address of its motion table in the 16 bytes in front of it; an empty scene has no TLAS and no table.
Ptr<uint4> noorrhi_motion_table(AccelerationStructureHandle scene) {
    if (scene.low == 0 && scene.high == 0)
        return noorrhi_pointer_at<uint4>(uint2(0, 0));
    const uint64_t prefix = (uint64_t(scene.low) | uint64_t(scene.high) << 32) - 16;
    return noorrhi_pointer_at<uint4>(Ptr<uint4>(prefix)[0].xy);
}

bool noorrhi_ends(HitVerdict verdict, uint flags) {
    return verdict == HitVerdict.AcceptAndEnd || (flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0;
}

//! Instances that move or deform are procedural boxes, whose shader binding table offset names their motion record. The main loop handles triangles
//! like the static trace; only a box enters the motion loop, which drives the nested query of a moving instance and has the second filter call site.
public bool traceRayInline<F : IHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, inout F filter, out RayHit hit) {
    RayQuery<RAY_FLAG_NONE> query;
    RayQuery<RAY_FLAG_NONE> nested;
    query.TraceRayInline(noorrhi_scene(scene), flags, mask, ray);
    RayCandidate committed = {};
    Ptr<uint4> table = noorrhi_pointer_at<uint4>(uint2(0, 0));
    bool tableRead = false;
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            RayCandidate candidate;
            candidate.t = query.CandidateTriangleRayT();
            candidate.barycentrics = query.CandidateTriangleBarycentrics();
            candidate.instanceIndex = query.CandidateInstanceIndex();
            candidate.instanceId = query.CandidateInstanceID();
            candidate.primitiveIndex = query.CandidatePrimitiveIndex();
            candidate.geometryIndex = query.CandidateGeometryIndex();
            candidate.frontFace = query.CandidateTriangleFrontFace();
            candidate.objectRayOrigin = query.CandidateObjectRayOrigin();
            candidate.objectRayDirection = query.CandidateObjectRayDirection();
            const HitVerdict verdict = filter.filter(candidate);
            if (verdict == HitVerdict.Ignore)
                continue;
            query.CommitNonOpaqueTriangleHit();
            if (verdict == HitVerdict.AcceptAndEnd)
                query.Abort();
            continue;
        }
        //! Only a procedural box reads the motion table, once per ray; without one, the box is no instance of this scene.
        if (!tableRead) {
            table = noorrhi_motion_table(scene);
            tableRead = true;
        }
        if (isNull(table))
            continue;
        const Ptr<uint4> record = table + query.CandidateInstanceContributionToHitGroupIndex() * 2;
        const uint4 info = record[0];
        const uint4 links = record[1];
        const uint instanceIndex = query.CandidateInstanceIndex();
        const uint instanceId = query.CandidateInstanceID();
        const float limit = query.CommittedStatus() == COMMITTED_NOTHING ? ray.TMax : query.CommittedRayT();
        const bool moving = info.y != 0;
        RayDesc objectRay = ray;
        objectRay.Origin = query.CandidateObjectRayOrigin();
        objectRay.Direction = query.CandidateObjectRayDirection();
        objectRay.TMax = limit;
        if (moving) {
            const Ptr<uint4> keys = table + info.x;
            const float3x4 worldToObject = invertAffine(interpolateMotion(noorrhi_pointer_at<MotionKey>(uint2(keys.low, keys.high)), info.y, time));
            objectRay.Origin = mul(worldToObject, float4(ray.Origin, 1.0));
            objectRay.Direction = mul(worldToObject, float4(ray.Direction, 0.0));
            nested.TraceRayInline(RaytracingAccelerationStructure(uint64_t(links.x) | uint64_t(links.y) << 32), flags, 0xff, objectRay);
        }
        RayCandidate found = {};
        bool accepted = false;
        bool ends = false;
        bool pending = true;
        for (;;) {
            bool triangle = false;
            uint geometry = query.CandidateGeometryIndex();
            uint primitive = query.CandidatePrimitiveIndex();
            float nearest = limit;
            if (moving) {
                if (!nested.Proceed())
                    break;
                triangle = nested.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE;
                geometry = nested.CandidateGeometryIndex();
                primitive = nested.CandidatePrimitiveIndex();
                if (nested.CommittedStatus() != COMMITTED_NOTHING)
                    nearest = nested.CommittedRayT();
            } else if (!pending) {
                break;
            }
            pending = false;
            RayCandidate candidate;
            candidate.instanceIndex = instanceIndex;
            candidate.instanceId = instanceId;
            candidate.primitiveIndex = primitive;
            candidate.geometryIndex = geometry;
            candidate.objectRayOrigin = objectRay.Origin;
            candidate.objectRayDirection = objectRay.Direction;
            bool opaque = false;
            if (triangle) {
                candidate.t = nested.CandidateTriangleRayT();
                candidate.barycentrics = nested.CandidateTriangleBarycentrics();
                candidate.frontFace = nested.CandidateTriangleFrontFace();
            } else {
                NoorRHIDeformedHit deformed;
                if (!noorrhi_intersect_deformed(noorrhi_pointer_at<uint4>(links.zw), geometry, primitive, time, objectRay.Origin, objectRay.Direction, ray.TMin,
                                                nearest, flags, info.z, deformed))
                    continue;
                candidate.t = deformed.t;
                candidate.barycentrics = deformed.barycentrics;
                candidate.frontFace = deformed.frontFace;
                opaque = deformed.opaque;
            }
            const HitVerdict verdict = opaque ? HitVerdict.Accept : filter.filter(candidate);
            if (verdict == HitVerdict.Ignore)
                continue;
            found = candidate;
            accepted = true;
            ends = noorrhi_ends(verdict, flags);
            if (!moving)
                break;
            if (triangle)
                nested.CommitNonOpaqueTriangleHit();
            else
                nested.CommitProceduralPrimitiveHit(candidate.t);
            if (ends)
                nested.Abort();
        }
        //! The nested query commits opaque triangles without a candidate, so its committed status, not the filter, decides a moving hit.
        if (moving) {
            accepted = nested.CommittedStatus() != COMMITTED_NOTHING;
            ends = ends || (flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0;
        }
        if (!accepted)
            continue;
        if (moving && nested.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            found.instanceIndex = instanceIndex;
            found.instanceId = instanceId;
            found.t = nested.CommittedRayT();
            found.barycentrics = nested.CommittedTriangleBarycentrics();
            found.primitiveIndex = nested.CommittedPrimitiveIndex();
            found.geometryIndex = nested.CommittedGeometryIndex();
            found.frontFace = nested.CommittedTriangleFrontFace();
        }
        query.CommitProceduralPrimitiveHit(found.t);
        committed = found;
        if (ends)
            query.Abort();
    }
    hit = {};
    if (query.CommittedStatus() == COMMITTED_NOTHING)
        return false;
    if (query.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        hit.t = committed.t;
        hit.barycentrics = committed.barycentrics;
        hit.instanceIndex = committed.instanceIndex;
        hit.instanceId = committed.instanceId;
        hit.primitiveIndex = committed.primitiveIndex;
        hit.geometryIndex = committed.geometryIndex;
        hit.frontFace = committed.frontFace;
        return true;
    }
    hit.t = query.CommittedRayT();
    hit.barycentrics = query.CommittedTriangleBarycentrics();
    hit.instanceIndex = query.CommittedInstanceIndex();
    hit.instanceId = query.CommittedInstanceID();
    hit.primitiveIndex = query.CommittedPrimitiveIndex();
    hit.geometryIndex = query.CommittedGeometryIndex();
    hit.frontFace = query.CommittedTriangleFrontFace();
    return true;
}

public bool traceRayInline(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, out RayHit hit) {
    NoorRHIAcceptAllHits filter;
    return traceRayInline(scene, flags, mask, ray, time, filter, hit);
}

public void traceRay<P>(AccelerationStructureHandle scene, uint flags, uint mask, uint hitGroupOffset, uint hitGroupStride, uint missIndex, RayDesc ray,
                        inout P payload) {
    TraceRay(noorrhi_scene(scene), flags, mask, hitGroupOffset, hitGroupStride, missIndex, ray, payload);
}

//! Runs callable shader index of the pipeline; the callable shaders of its libraries count in library order.
public void callShader<P>(uint index, inout P payload) {
    CallShader(index, payload);
}

public uint3 launchIndex() { return DispatchRaysIndex(); }
public uint3 launchSize() { return DispatchRaysDimensions(); }
public float hitT() { return RayTCurrent(); }
public float rayTMin() { return RayTMin(); }
public uint hitInstanceIndex() { return InstanceIndex(); }
public uint hitInstanceId() { return InstanceID(); }
public uint hitPrimitiveIndex() { return PrimitiveIndex(); }
public uint hitGeometryIndex() { return GeometryIndex(); }
public bool hitFrontFace() { return HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE; }
public float3 worldRayOrigin() { return WorldRayOrigin(); }
public float3 worldRayDirection() { return WorldRayDirection(); }
public float3x4 objectToWorld() { return ObjectToWorld3x4(); }
public float3x4 worldToObject() { return WorldToObject3x4(); }
public void ignoreHit() { IgnoreHit(); }
public void acceptHitAndEndSearch() { AcceptHitAndEndSearch(); }

#else

//! The TLAS needs at most 64 entries. A BLAS path holds one entry per wide level, and RayTracingBuild::clusterLevels + 1 bounds the levels.
static const uint noorrhi_stack_size = 64 + 128;
static uint noorrhi_stack[noorrhi_stack_size];
static const uint noorrhi_node_words = 4;
static const uint noorrhi_wide_node_words = 6;
static const uint noorrhi_instance_words = 7;
static const uint noorrhi_triangle_words = 3;
static const uint noorrhi_none = 0xffffffffu;

static const uint noorrhi_empty_child = 0xffffffffu;
static const uint noorrhi_verdict_ignore = 0;
static const uint noorrhi_verdict_accept = 1;
static const uint noorrhi_verdict_end = 2;

static const uint noorrhi_instance_cull_disable = 1;
static const uint noorrhi_instance_front_counter_clockwise = 2;
static const uint noorrhi_instance_force_opaque = 4;
static const uint noorrhi_instance_force_no_opaque = 8;
//! The instance has a motion record, whose index stands in its shader binding table offset.
static const uint noorrhi_instance_motion = 0x80;

//! Slang allows the built-in type only in ray tracing stages, so WGSL compute rejects it.
public struct BuiltInTriangleIntersectionAttributes {
    public float2 barycentrics;
}

struct NoorRHICandidate {
    float t;
    float2 barycentrics;
    uint instanceIndex;
    uint instanceId;
    uint primitiveIndex;
    uint geometryIndex;
    uint hitGroupBase;
    bool frontFace;
    float3 objectRayOrigin;
    float3 objectRayDirection;
}

interface INoorRHIHitFilter {
    [mutating] uint filter(NoorRHICandidate candidate, RayDesc ray);
}

struct NoorRHIAcceptAll : INoorRHIHitFilter {
    [mutating] uint filter(NoorRHICandidate candidate, RayDesc ray) { return noorrhi_verdict_accept; }
}

struct NoorRHIPublicFilter<F : IHitFilter> : INoorRHIHitFilter {
    F inner;

    [mutating] uint filter(NoorRHICandidate candidate, RayDesc ray) {
        RayCandidate publicCandidate;
        publicCandidate.t = candidate.t;
        publicCandidate.barycentrics = candidate.barycentrics;
        publicCandidate.instanceIndex = candidate.instanceIndex;
        publicCandidate.instanceId = candidate.instanceId;
        publicCandidate.primitiveIndex = candidate.primitiveIndex;
        publicCandidate.geometryIndex = candidate.geometryIndex;
        publicCandidate.frontFace = candidate.frontFace;
        publicCandidate.objectRayOrigin = candidate.objectRayOrigin;
        publicCandidate.objectRayDirection = candidate.objectRayDirection;
        return uint(inner.filter(publicCandidate));
    }
}

Ptr<uint4> noorrhi_words(uint low, uint high) {
    Ptr<uint4> pointer;
    pointer.low = low;
    pointer.high = high;
    return pointer;
}

float noorrhi_safe(float value) {
    return abs(value) > 1e-20 ? value : (value < 0.0 ? -1e-20 : 1e-20);
}

bool noorrhi_box(uint4 low, uint4 high, float3 origin, float3 inverse, float tMin, float tMax, out float tNear) {
    const float3 first = (asfloat(low.xyz) - origin) * inverse;
    const float3 second = (asfloat(high.xyz) - origin) * inverse;
    const float3 near = min(first, second);
    const float3 far = max(first, second);
    tNear = max(max(near.x, near.y), max(near.z, tMin));
    return low.w != noorrhi_empty_child && tNear <= min(min(far.x, far.y), min(far.z, tMax));
}

float3 noorrhi_transform_point(Ptr<uint4> rows, float3 point) {
    const float4 x = asfloat(rows[0]);
    const float4 y = asfloat(rows[1]);
    const float4 z = asfloat(rows[2]);
    return float3(dot(x.xyz, point) + x.w, dot(y.xyz, point) + y.w, dot(z.xyz, point) + z.w);
}

float3 noorrhi_transform_vector(Ptr<uint4> rows, float3 vector) {
    return float3(dot(asfloat(rows[0]).xyz, vector), dot(asfloat(rows[1]).xyz, vector), dot(asfloat(rows[2]).xyz, vector));
}

struct NoorRHITraversal {
    float tMax;
    bool found;
    bool done;
    NoorRHICandidate hit;
}

struct NoorRHIInstanceRay {
    float3 origin;
    float3 direction;
    float3 inverse;
    uint octant;
    uint item;
    uint4 info;
    uint2 deform;
    float time;
}

uint noorrhi_byte(uint2 plane, uint slot) {
    return (plane[slot >> 2] >> ((slot & 3) * 8)) & 0xffu;
}

float noorrhi_scale(uint exponents, uint axis) {
    return asfloat(((exponents >> (axis * 8)) & 0xffu) << 23);
}

//! A wide node is 6 words: origin and exponents, 8 child descriptors, then the quantized low and high planes of 8 boxes, 8 bytes per axis.
uint noorrhi_wide_hits(Ptr<uint4> node, NoorRHIInstanceRay instanceRay, float tMin, float tMax) {
    const uint4 header = node[0];
    const uint4 descriptors0 = node[1];
    const uint4 descriptors1 = node[2];
    const uint4 planes0 = node[3];
    const uint4 planes1 = node[4];
    const uint4 planes2 = node[5];
    const float3 scale = float3(noorrhi_scale(header.w, 0), noorrhi_scale(header.w, 1), noorrhi_scale(header.w, 2));
    const float3 slope = scale * instanceRay.inverse;
    const float3 offset = (asfloat(header.xyz) - instanceRay.origin) * instanceRay.inverse;
    const uint octant = instanceRay.octant;
    const uint2 nearX = (octant & 1) != 0 ? planes1.zw : planes0.xy;
    const uint2 farX = (octant & 1) != 0 ? planes0.xy : planes1.zw;
    const uint2 nearY = (octant & 2) != 0 ? planes2.xy : planes0.zw;
    const uint2 farY = (octant & 2) != 0 ? planes0.zw : planes2.xy;
    const uint2 nearZ = (octant & 4) != 0 ? planes2.zw : planes1.xy;
    const uint2 farZ = (octant & 4) != 0 ? planes1.xy : planes2.zw;
    uint hits = 0;
    [unroll]
    for (uint slot = 0; slot < 8; ++slot) {
        const uint descriptor = slot < 4 ? descriptors0[slot] : descriptors1[slot - 4];
        const float3 near = float3(noorrhi_byte(nearX, slot), noorrhi_byte(nearY, slot), noorrhi_byte(nearZ, slot)) * slope + offset;
        const float3 far = float3(noorrhi_byte(farX, slot), noorrhi_byte(farY, slot), noorrhi_byte(farZ, slot)) * slope + offset;
        const float entry = max(max(near.x, near.y), max(near.z, tMin));
        const float exit = min(min(far.x, far.y), min(far.z, tMax));
        if (descriptor != noorrhi_none && entry <= exit)
            hits |= 1u << (slot ^ octant);
    }
    return hits;
}

//! The hit of a static triangle of a software BLAS, with the culling and the opacity of the instance and the ray.
bool noorrhi_static_triangle(Ptr<uint4> triangle, uint4 word0, uint4 word1, NoorRHIInstanceRay instanceRay, RayDesc ray, uint flags, uint instanceFlags,
                             float tMax, out float t, out float u, out float v, out bool frontFace, out bool opaque) {
    t = 0.0;
    u = 0.0;
    v = 0.0;
    frontFace = false;
    opaque = false;
    const uint4 word2 = triangle[2];
    const float3 vertex = asfloat(word0.xyz);
    const float3 edge1 = asfloat(word1.xyz);
    const float3 edge2 = asfloat(word2.xyz);
    const float3 p = cross(instanceRay.direction, edge2);
    const float determinant = dot(edge1, p);
    if (determinant == 0.0)
        return false;
    const float reciprocal = 1.0 / determinant;
    const float3 s = instanceRay.origin - vertex;
    u = dot(s, p) * reciprocal;
    if (u < 0.0 || u > 1.0)
        return false;
    const float3 q = cross(s, edge1);
    v = dot(instanceRay.direction, q) * reciprocal;
    if (v < 0.0 || u + v > 1.0)
        return false;
    t = dot(edge2, q) * reciprocal;
    if (t < ray.TMin || t > tMax)
        return false;
    frontFace = (determinant > 0.0) != ((instanceFlags & noorrhi_instance_front_counter_clockwise) != 0);
    if ((instanceFlags & noorrhi_instance_cull_disable) == 0) {
        if ((flags & RAY_FLAG_CULL_BACK_FACING_TRIANGLES) != 0 && !frontFace)
            return false;
        if ((flags & RAY_FLAG_CULL_FRONT_FACING_TRIANGLES) != 0 && frontFace)
            return false;
    }
    opaque = (word2.w & 1u) != 0;
    if ((instanceFlags & noorrhi_instance_force_opaque) != 0)
        opaque = true;
    if ((instanceFlags & noorrhi_instance_force_no_opaque) != 0)
        opaque = false;
    if ((flags & RAY_FLAG_FORCE_OPAQUE) != 0)
        opaque = true;
    if ((flags & RAY_FLAG_FORCE_NON_OPAQUE) != 0)
        opaque = false;
    if ((flags & RAY_FLAG_CULL_OPAQUE) != 0 && opaque)
        return false;
    if ((flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 && !opaque)
        return false;
    return true;
}

void noorrhi_test_triangles<F : INoorRHIHitFilter>(Ptr<uint4> triangles, uint first, uint count, NoorRHIInstanceRay instanceRay, RayDesc ray, uint flags,
                                                   inout F filter, inout NoorRHITraversal traversal) {
    const uint instanceFlags = instanceRay.info.w >> 24;
    for (uint primitive = first; primitive < first + count; ++primitive) {
        const Ptr<uint4> triangle = triangles + primitive * noorrhi_triangle_words;
        const uint4 word0 = triangle[0];
        const uint4 word1 = triangle[1];
        float t;
        float u;
        float v;
        bool frontFace;
        bool opaque;
        //! A deformed triangle meets the ray at its place at the time; both kinds share one filter call, which the compiler inlines.
        if (any(instanceRay.deform != 0)) {
            NoorRHIDeformedHit found;
            if (!noorrhi_intersect_deformed(noorrhi_pointer_at<uint4>(instanceRay.deform), word1.w, word0.w, instanceRay.time, instanceRay.origin,
                                            instanceRay.direction, ray.TMin, traversal.tMax, flags, instanceFlags, found))
                continue;
            t = found.t;
            u = found.barycentrics.x;
            v = found.barycentrics.y;
            frontFace = found.frontFace;
            opaque = found.opaque;
        } else if (!noorrhi_static_triangle(triangle, word0, word1, instanceRay, ray, flags, instanceFlags, traversal.tMax, t, u, v, frontFace, opaque))
            continue;
        NoorRHICandidate candidate;
        candidate.t = t;
        candidate.barycentrics = float2(u, v);
        candidate.instanceIndex = instanceRay.item;
        candidate.instanceId = instanceRay.info.z & 0x00ffffffu;
        candidate.primitiveIndex = word0.w;
        candidate.geometryIndex = word1.w;
        candidate.hitGroupBase = instanceRay.info.w & 0x00ffffffu;
        candidate.frontFace = frontFace;
        candidate.objectRayOrigin = instanceRay.origin;
        candidate.objectRayDirection = instanceRay.direction;
        const uint verdict = opaque ? noorrhi_verdict_accept : filter.filter(candidate, ray);
        if (verdict == noorrhi_verdict_ignore)
            continue;
        traversal.hit = candidate;
        traversal.tMax = t;
        traversal.found = true;
        if (verdict == noorrhi_verdict_end || (flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0) {
            traversal.done = true;
            return;
        }
    }
}

//! Children are visited in the order of their slot index xor the ray octant, which the builder made front to back. A group is a node index above an 8-bit hit mask.
void noorrhi_traverse_blas<F : INoorRHIHitFilter>(NoorRHIInstanceRay instanceRay, RayDesc ray, uint flags, inout F filter,
                                                  inout NoorRHITraversal traversal, uint base) {
    const Ptr<uint4> blas = noorrhi_words(instanceRay.info.x, instanceRay.info.y);
    const Ptr<uint4> nodes = blas + 4u;
    const Ptr<uint4> triangles = blas + (blas[0].z >> 4);
    uint depth = base;
    uint group = noorrhi_wide_hits(nodes, instanceRay, ray.TMin, traversal.tMax);
    for (;;) {
        if ((group & 0xffu) == 0) {
            if (depth == base)
                return;
            group = noorrhi_stack[--depth];
            continue;
        }
        const uint slot = firstbitlow(group) ^ instanceRay.octant;
        group &= group - 1;
        const uint descriptor = nodes[(group >> 8) * noorrhi_wide_node_words + 1 + (slot >> 2)][slot & 3];
        const uint reference = descriptor >> 3;
        const uint count = descriptor & 7u;
        if (count == 0) {
            if ((group & 0xffu) != 0)
                noorrhi_stack[depth++] = group;
            group = reference << 8 | noorrhi_wide_hits(nodes + reference * noorrhi_wide_node_words, instanceRay, ray.TMin, traversal.tMax);
            continue;
        }
        noorrhi_test_triangles(triangles, reference, count, instanceRay, ray, flags, filter, traversal);
        if (traversal.done)
            return;
    }
}

float3 noorrhi_inverse(float3 direction) {
    return 1.0 / float3(noorrhi_safe(direction.x), noorrhi_safe(direction.y), noorrhi_safe(direction.z));
}

//! Without a time, the instances that move or deform are skipped.
bool noorrhi_traverse<F : INoorRHIHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, bool timed, inout F filter,
                                             out NoorRHICandidate hit) {
    const Ptr<uint4> tlas = noorrhi_words(scene.low, scene.high);
    const Ptr<uint4> motion = noorrhi_pointer_at<uint4>(tlas[3].xy);
    const Ptr<uint4> tlasNodes = tlas + 4u;
    const Ptr<uint4> instances = tlas + (tlas[0].z >> 4);
    const float3 worldInverse = noorrhi_inverse(ray.Direction);
    NoorRHITraversal traversal = {};
    traversal.tMax = ray.TMax;
    uint depth = 0;
    uint node = 0;
    for (;;) {
        const Ptr<uint4> entry = tlasNodes + node * noorrhi_node_words;
        const uint4 low0 = entry[0];
        const uint4 high0 = entry[1];
        const uint4 low1 = entry[2];
        const uint4 high1 = entry[3];
        float near0;
        float near1;
        const bool hit0 = noorrhi_box(low0, high0, ray.Origin, worldInverse, ray.TMin, traversal.tMax, near0);
        const bool hit1 = noorrhi_box(low1, high1, ray.Origin, worldInverse, ray.TMin, traversal.tMax, near1);
        for (uint side = 0; side < 2; ++side) {
            const uint4 low = side == 0 ? low0 : low1;
            const uint4 high = side == 0 ? high0 : high1;
            if (!(side == 0 ? hit0 : hit1) || high.w == 0)
                continue;
            for (uint item = low.w; item < low.w + high.w; ++item) {
                const Ptr<uint4> instance = instances + item * noorrhi_instance_words;
                NoorRHIInstanceRay instanceRay;
                instanceRay.info = instance[6];
                if (((instanceRay.info.z >> 24) & mask) == 0)
                    continue;
                instanceRay.item = item;
                instanceRay.deform = uint2(0);
                instanceRay.time = time;
                instanceRay.origin = noorrhi_transform_point(instance, ray.Origin);
                instanceRay.direction = noorrhi_transform_vector(instance, ray.Direction);
                if (((instanceRay.info.w >> 24) & noorrhi_instance_motion) != 0) {
                    if (!timed)
                        continue;
                    const Ptr<uint4> record = motion + (instanceRay.info.w & 0x00ffffffu) * 2;
                    const uint4 recordInfo = record[0];
                    instanceRay.info.w = (instanceRay.info.w & 0xff000000u) | recordInfo.w;
                    instanceRay.deform = record[1].zw;
                    if (recordInfo.y != 0) {
                        const Ptr<uint4> keys = motion + recordInfo.x;
                        const float3x4 worldToObject =
                            invertAffine(interpolateMotion(noorrhi_pointer_at<MotionKey>(uint2(keys.low, keys.high)), recordInfo.y, time));
                        instanceRay.origin = mul(worldToObject, float4(ray.Origin, 1.0));
                        instanceRay.direction = mul(worldToObject, float4(ray.Direction, 0.0));
                    }
                }
                instanceRay.inverse = noorrhi_inverse(instanceRay.direction);
                instanceRay.octant = (instanceRay.direction.x < 0.0 ? 1u : 0u) | (instanceRay.direction.y < 0.0 ? 2u : 0u)
                                     | (instanceRay.direction.z < 0.0 ? 4u : 0u);
                noorrhi_traverse_blas(instanceRay, ray, flags, filter, traversal, depth);
                if (traversal.done) {
                    hit = traversal.hit;
                    return true;
                }
            }
        }
        const bool inner0 = hit0 && high0.w == 0;
        const bool inner1 = hit1 && high1.w == 0;
        if (inner0 && inner1) {
            const bool secondFirst = near1 < near0;
            node = secondFirst ? low1.w : low0.w;
            noorrhi_stack[depth++] = secondFirst ? low0.w : low1.w;
            continue;
        }
        if (inner0 || inner1) {
            node = inner0 ? low0.w : low1.w;
            continue;
        }
        if (depth == 0)
            break;
        node = noorrhi_stack[--depth];
    }
    hit = traversal.hit;
    return traversal.found;
}

RayHit noorrhi_ray_hit(NoorRHICandidate candidate) {
    RayHit hit;
    hit.t = candidate.t;
    hit.barycentrics = candidate.barycentrics;
    hit.instanceIndex = candidate.instanceIndex;
    hit.instanceId = candidate.instanceId;
    hit.primitiveIndex = candidate.primitiveIndex;
    hit.geometryIndex = candidate.geometryIndex;
    hit.frontFace = candidate.frontFace;
    return hit;
}

public bool traceRayInline(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, out RayHit hit) {
    hit = {};
    NoorRHIAcceptAll filter;
    NoorRHICandidate candidate;
    if (!noorrhi_traverse(scene, flags, mask, ray, 0.0, false, filter, candidate))
        return false;
    hit = noorrhi_ray_hit(candidate);
    return true;
}

public bool traceRayInline(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, out RayHit hit) {
    hit = {};
    NoorRHIAcceptAll filter;
    NoorRHICandidate candidate;
    if (!noorrhi_traverse(scene, flags, mask, ray, time, true, filter, candidate))
        return false;
    hit = noorrhi_ray_hit(candidate);
    return true;
}

public bool traceRayInline<F : IHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, inout F filter, out RayHit hit) {
    hit = {};
    NoorRHIPublicFilter<F> adapter;
    adapter.inner = filter;
    NoorRHICandidate candidate;
    const bool found = noorrhi_traverse(scene, flags, mask, ray, 0.0, false, adapter, candidate);
    filter = adapter.inner;
    if (!found)
        return false;
    hit = noorrhi_ray_hit(candidate);
    return true;
}

public bool traceRayInline<F : IHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, inout F filter, out RayHit hit) {
    hit = {};
    NoorRHIPublicFilter<F> adapter;
    adapter.inner = filter;
    NoorRHICandidate candidate;
    const bool found = noorrhi_traverse(scene, flags, mask, ray, time, true, adapter, candidate);
    filter = adapter.inner;
    if (!found)
        return false;
    hit = noorrhi_ray_hit(candidate);
    return true;
}

#if defined(NOORRHI_RAYTRACING_LAUNCH)

public interface IRayPayload {
    [mutating] void noorrhiMiss(uint shader);
    [mutating] void noorrhiClosestHit(uint shader, BuiltInTriangleIntersectionAttributes attributes);
    [mutating] void noorrhiAnyHit(uint shader, BuiltInTriangleIntersectionAttributes attributes);
}

struct NoorRHIHitState {
    float t;
    float tMin;
    uint instanceIndex;
    uint instanceId;
    uint primitiveIndex;
    uint geometryIndex;
    bool frontFace;
    float3 origin;
    float3 direction;
    uint instanceLow;
    uint instanceHigh;
}

static uint3 noorrhi_launch_index;
static NoorRHIHitState noorrhi_hit;
static uint noorrhi_verdict;

uint4 noorrhi_launch(uint index) { return noorrhi_root_words(index); }

public bool beginRayLaunch(uint3 id) {
    if (any(id >= noorrhi_launch(0).xyz))
        return false;
    noorrhi_launch_index = id;
    return true;
}

public uint3 launchIndex() { return noorrhi_launch_index; }
public uint3 launchSize() { return noorrhi_launch(0).xyz; }
public float hitT() { return noorrhi_hit.t; }
public float rayTMin() { return noorrhi_hit.tMin; }
public uint hitInstanceIndex() { return noorrhi_hit.instanceIndex; }
public uint hitInstanceId() { return noorrhi_hit.instanceId; }
public uint hitPrimitiveIndex() { return noorrhi_hit.primitiveIndex; }
public uint hitGeometryIndex() { return noorrhi_hit.geometryIndex; }
public bool hitFrontFace() { return noorrhi_hit.frontFace; }
public float3 worldRayOrigin() { return noorrhi_hit.origin; }
public float3 worldRayDirection() { return noorrhi_hit.direction; }
public void ignoreHit() { noorrhi_verdict = noorrhi_verdict_ignore; }
public void acceptHitAndEndSearch() { noorrhi_verdict = noorrhi_verdict_end; }

float3x4 noorrhi_rows(uint first) {
    const Ptr<uint4> rows = noorrhi_words(noorrhi_hit.instanceLow, noorrhi_hit.instanceHigh) + first;
    return float3x4(asfloat(rows[0]), asfloat(rows[1]), asfloat(rows[2]));
}

public float3x4 worldToObject() { return noorrhi_rows(0); }
public float3x4 objectToWorld() { return noorrhi_rows(3); }

void noorrhi_begin_ray(RayDesc ray) {
    noorrhi_hit = {};
    noorrhi_hit.tMin = ray.TMin;
    noorrhi_hit.origin = ray.Origin;
    noorrhi_hit.direction = ray.Direction;
}

BuiltInTriangleIntersectionAttributes noorrhi_set_hit(AccelerationStructureHandle scene, NoorRHICandidate candidate) {
    const Ptr<uint4> tlas = noorrhi_words(scene.low, scene.high);
    const Ptr<uint4> instance = tlas + (tlas[0].z >> 4) + candidate.instanceIndex * noorrhi_instance_words;
    noorrhi_hit.t = candidate.t;
    noorrhi_hit.instanceIndex = candidate.instanceIndex;
    noorrhi_hit.instanceId = candidate.instanceId;
    noorrhi_hit.primitiveIndex = candidate.primitiveIndex;
    noorrhi_hit.geometryIndex = candidate.geometryIndex;
    noorrhi_hit.frontFace = candidate.frontFace;
    noorrhi_hit.instanceLow = instance.low;
    noorrhi_hit.instanceHigh = instance.high;
    BuiltInTriangleIntersectionAttributes attributes;
    attributes.barycentrics = candidate.barycentrics;
    return attributes;
}

uint2 noorrhi_hit_group(NoorRHICandidate candidate, uint offset, uint stride) {
    const uint record = candidate.hitGroupBase + offset + candidate.geometryIndex * stride;
    if (record >= noorrhi_launch(1).x)
        return uint2(noorrhi_none, noorrhi_none);
    const uint4 tables = noorrhi_launch(2);
    Ptr<uint2> groups;
    groups.low = tables.z;
    groups.high = tables.w;
    return groups[record];
}

struct NoorRHIAnyHitFilter<P : IRayPayload> : INoorRHIHitFilter {
    P payload;
    AccelerationStructureHandle scene;
    uint offset;
    uint stride;

    [mutating] uint filter(NoorRHICandidate candidate, RayDesc ray) {
        const uint shader = noorrhi_hit_group(candidate, offset, stride).y;
        if (shader == noorrhi_none)
            return noorrhi_verdict_accept;
        const BuiltInTriangleIntersectionAttributes attributes = noorrhi_set_hit(scene, candidate);
        noorrhi_verdict = noorrhi_verdict_accept;
        payload.noorrhiAnyHit(shader, attributes);
        return noorrhi_verdict;
    }
}

public void traceRay<P : IRayPayload>(AccelerationStructureHandle scene, uint flags, uint mask, uint hitGroupOffset, uint hitGroupStride, uint missIndex,
                                      RayDesc ray, inout P payload) {
    noorrhi_begin_ray(ray);
    NoorRHIAnyHitFilter<P> filter;
    filter.payload = payload;
    filter.scene = scene;
    filter.offset = hitGroupOffset;
    filter.stride = hitGroupStride;
    NoorRHICandidate candidate;
    const bool found = noorrhi_traverse(scene, flags, mask, ray, 0.0, false, filter, candidate);
    payload = filter.payload;
    if (found) {
        if ((flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER) != 0)
            return;
        const uint shader = noorrhi_hit_group(candidate, hitGroupOffset, hitGroupStride).x;
        if (shader == noorrhi_none)
            return;
        const BuiltInTriangleIntersectionAttributes attributes = noorrhi_set_hit(scene, candidate);
        payload.noorrhiClosestHit(shader, attributes);
        return;
    }
    const uint4 counts = noorrhi_launch(0);
    if (missIndex >= counts.w)
        return;
    const uint4 tables = noorrhi_launch(2);
    Ptr<uint> misses;
    misses.low = tables.x;
    misses.high = tables.y;
    const uint shader = misses[missIndex];
    if (shader != noorrhi_none)
        payload.noorrhiMiss(shader);
}

//! The software pipeline replaces this body with a switch that calls the linked callable function of index.
[noinline]
P noorrhi_callable<P>(uint index, P payload) {
    return payload;
}

public void callShader<P>(uint index, inout P payload) {
    payload = noorrhi_callable(index, payload);
}

#endif

#endif
