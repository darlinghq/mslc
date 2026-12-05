// EXPECT: valid
// DISASM: OpAtomicIAdd
// DISASM: OpAtomicLoad
// DISASM: OpAtomicStore
// DISASM: OpAtomicUMax
// DISASM-MATCH: OpAtomicStore %[0-9]+ %uint_1[^ ]* %uint_0[^ ]* %[^ ]+
// DISASM-MATCH: OpAtomicIAdd %uint %[0-9]+ %uint_1[^ ]* %uint_0[^ ]* %[^ ]+
// DISASM-MATCH: OpAtomicUMax %uint %[0-9]+ %uint_1[^ ]* %uint_0[^ ]* %[^ ]+
// DISASM-MATCH: OpAtomicLoad %uint %[0-9]+ %uint_1[^ ]* %uint_0[^ ]*
// DISASM-MATCH: OpAtomicCompareExchange %uint %[0-9]+ %uint_1[^ ]* %uint_0[^ ]* %uint_0[^ ]*
// Apple accepts the enumerator spelled through its enumeration name, for every atomic function.
#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_uint *c [[buffer(0)]], device uint *o [[buffer(1)]]) {
  atomic_store_explicit(c, 0u, metal::memory_order::memory_order_relaxed);
  uint a = atomic_fetch_add_explicit(c, 1u, metal::memory_order::memory_order_relaxed);
  uint m = atomic_fetch_max_explicit(c, a, metal::memory_order::memory_order_relaxed);
  uint e = m;
  atomic_compare_exchange_weak_explicit(c, &e, 3u, metal::memory_order::memory_order_relaxed, metal::memory_order::memory_order_relaxed);
  o[0] = atomic_load_explicit(c, metal::memory_order::memory_order_relaxed);
}
