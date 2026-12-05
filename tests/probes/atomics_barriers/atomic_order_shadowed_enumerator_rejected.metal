// EXPECT: error takes memory_order_relaxed
// Apple rejects the call when a user namespace memory_order declares its own memory_order_relaxed.
#include <metal_stdlib>
using namespace metal;
namespace memory_order { constant uint memory_order_relaxed = 5; }
kernel void k(device atomic_uint *c [[buffer(0)]], device uint *o [[buffer(1)]]) {
  o[0] = atomic_fetch_add_explicit(c, 1u, memory_order::memory_order_relaxed);
}
