// EXPECT: error union "U" has no value form
//
// mslc is stricter than Apple, which accepts a union local, field, argument and return value. A union is lowered
// as bytes reached through a buffer pointer, and a local has no such pointer.
union U { float a; uint b; };
kernel void union_named_local_value_rejected(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    union U u;
    u.a = 1.0;
    out[i] = u.b;
}
