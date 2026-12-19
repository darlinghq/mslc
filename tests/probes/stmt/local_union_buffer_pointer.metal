// EXPECT: valid
//
// A union defined in a block, reached through a buffer pointer, the one place a union is lowered. Apple: accepted.
kernel void local_union_buffer_pointer(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    union U { float a; uint b; };
    static_assert(sizeof(U) == 4, "size");
    device U *p = (device U *)out;
    p[i].a = 1.0;
}
