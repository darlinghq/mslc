// EXPECT: error packed or unaligned member
// An unaligned bool vector member of a __attribute__((packed)) struct cannot bind device bool3&.
#include <metal_stdlib>
using namespace metal;

struct __attribute__((packed)) P { char c; bool3 b; };
static void flip(device bool3& v) { v = !v; }
kernel void k(device P* p [[buffer(0)]]) { flip(p[0].b); }
