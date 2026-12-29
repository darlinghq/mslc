// EXPECT: error array<T, N> of an entry point
// A by-value array<T, N> parameter of an entry point is not lowered.
#include <metal_stdlib>
using namespace metal;
kernel void k(array<float, 4> b [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = b[0];
}
