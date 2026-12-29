// EXPECT: error multi-dimensional array<T, N>
// A device pointer to a multi-dimensional array<T, N> is refused cleanly.
#include <metal_stdlib>
using namespace metal;
kernel void k(const device array<array<uint, 2>, 3>* b [[buffer(0)]], device uint* out [[buffer(1)]]) {
    out[0] = (*b)[0][0];
}
