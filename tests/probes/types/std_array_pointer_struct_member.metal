// EXPECT: valid
// Tint-style module-vars structs holding device, constant, thread and threadgroup pointers to array<T, N>.
// DISASM: OpTypeRuntimeArray %uint
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
struct BufOnly {
    const device array<uint, 1>* raw;
    const device array<Pair, 1>* pairs;
};
struct MixedVars {
    const device array<uint, 1>* raw;
    thread array<float2, 3>* verts;
    threadgroup array<float, 4>* scratch;
    thread uint* idx;
};
static float readBufOnly(BufOnly b, uint i) {
    return as_type<float>((*b.raw)[i]) + (*b.pairs)[i].a + (*b.pairs)[i].b;
}
static float4 readMixed(uint vid, MixedVars vars) {
    (*vars.idx) = vid;
    uint k = (*vars.idx) * 2u;
    float w = as_type<float>((*vars.raw)[k]) + as_type<float>((*vars.raw)[k + 1u]);
    (*vars.scratch)[vid & 3u] = w;
    float2 pos = (*vars.verts)[vid % 3u];
    return float4(pos, (*vars.scratch)[vid & 3u], w);
}
kernel void k(
    const device array<uint, 1>* raw [[buffer(0)]],
    const device array<Pair, 1>* pairs [[buffer(1)]],
    device float4* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    thread array<float2, 3> tri = array<float2, 3>{float2(-1.0f), float2(-1.0f, 3.0f), float2(3.0f, -1.0f)};
    threadgroup array<float, 4> tg;
    thread uint idx = 0u;
    BufOnly empty = {};
    (void)empty;
    BufOnly bo = BufOnly{.raw = raw, .pairs = pairs};
    MixedVars vars = MixedVars{.raw = raw, .verts = &tri, .scratch = &tg, .idx = &idx};
    out[tid] = readMixed(tid, vars) + float4(readBufOnly(bo, tid));
}
