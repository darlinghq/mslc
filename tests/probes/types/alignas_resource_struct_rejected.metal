// EXPECT: error is less than its natural alignment
//
// A struct with a sampler field has alignment 8; alignas(4) is under it.
#include <metal_stdlib>
using namespace metal;
struct alignas(4) R { sampler s; };
kernel void alignas_resource_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
