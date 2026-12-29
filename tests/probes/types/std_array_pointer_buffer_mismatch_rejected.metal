// EXPECT: error not the same element type
// A device array<uint, 1>* does not match a device uint* parameter.
#include <metal_stdlib>
using namespace metal;
static uint readOne(const device uint* p) { return p[0]; }
kernel void k(const device array<uint, 1>* b [[buffer(0)]], device uint* out [[buffer(1)]]) {
    out[0] = readOne(b);
}
