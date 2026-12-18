// EXPECT: error is a pointer, a matrix or an atomic that packed puts at an offset its type cannot have
//
// An atomic in a packed struct is unaligned even at offset 0, because the struct itself may start at any byte. An
// atomic instruction needs the whole word at an aligned address, so there is nothing to lower it to.
struct __attribute__((packed)) P { atomic_uint a; uchar c; };
kernel void packed_attribute_atomic_member_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    atomic_fetch_add_explicit(&b[i].a, 1u, memory_order_relaxed);
}
