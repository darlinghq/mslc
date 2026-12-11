// EXPECT: error is less than the minimum alignment 8
//
// An auto alias of a texture is held to a pointer's alignment of 8 (local_decls.cpp, resource alias path).
#include <metal_stdlib>
using namespace metal;
kernel void alignas_auto_resource_alias_rejected(device float *out [[buffer(0)]], texture2d<float> t [[texture(0)]],
    uint i [[thread_position_in_grid]])
{
    alignas(4) auto a = t;
    out[i] = a.read(uint2(0)).x;
}
