// EXPECT: error compatible types
// Pointer difference between device array<float, 4>* and device float* is refused.
#include <metal_stdlib>
using namespace metal;
kernel void k(
    const device array<float, 4>* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device long* out [[buffer(2)]])
{
    out[0] = a - b;
}
