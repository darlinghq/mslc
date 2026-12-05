// C-style casts of a device pointer to another pointee: a char buffer read as uint, half4, a
// struct with a float3 (stride 32) and packed_float3 (stride 12), and a nested cast whose inner
// half stays a char pointer, as ggml steps a row by a byte stride.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=32 local=8 seed=1 cases=3 elems=4096

struct S { float3 a; uint b; };

inline uint read_word(const device char *buf, uint at) {
    return *(device const uint*)(buf + at);
}

kernel void pointer_cast_forms(
    device const char* raw [[buffer(0)]],
    device uint* out [[buffer(1)]],
    device const uint* bytes [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint sum = read_word(raw, i * 4);
    device const uint* w = (device const uint*)(raw + 8) + i;
    sum += w[1] * 3u;
    half4 h = *((device const half4*)(raw + 16 + i * 8));
    sum += as_type<uint2>(h).x ^ as_type<uint2>(h).y;
    device const S* s = (device const S*)(raw + 32);
    sum += as_type<uint>(s[i].a.y) + s[i].b;
    device const packed_float3* pf = (device const packed_float3*)(raw + 4);
    sum += as_type<uint>(pf[i].z);
    device const uint* row = (device const uint*)((device const char*)raw + i * 16);
    sum += row[2];
    device uint* o = (device uint*)((device char*)out + i * 4);
    *o = sum + (bytes[i] & 0u);
}
