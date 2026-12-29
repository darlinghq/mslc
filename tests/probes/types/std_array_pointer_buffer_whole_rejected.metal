// EXPECT: error indexed down to an element
// Dereferencing a device pointer to array<T, N> without indexing an element is refused.
#include <metal_stdlib>
using namespace metal;
kernel void k(const device array<uint, 4>* b [[buffer(0)]], device uint* out [[buffer(1)]]) {
    array<uint, 4> copy = *b;
    out[0] = copy[0];
}
