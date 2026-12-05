// EXPECT: error takes memory_order_relaxed
// Apple: "no member named 'memory_order_seq_cst' in 'metal::memory_order'".
#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_uint *c [[buffer(0)]], device uint *o [[buffer(1)]]) {
  o[0] = atomic_fetch_add_explicit(c, 1u, memory_order::memory_order_seq_cst);
}
