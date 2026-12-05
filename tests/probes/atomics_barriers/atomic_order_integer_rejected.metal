// EXPECT: error takes memory_order_relaxed
// Apple: "no matching function for call to 'atomic_fetch_add_explicit'" for a plain 0.
#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_uint *c [[buffer(0)]], device uint *o [[buffer(1)]]) {
  o[0] = atomic_fetch_add_explicit(c, 1u, 0);
}
