// EXPECT: error union "U" has no value form
//
// mslc is stricter than Apple: a struct with a union field is read and written in its buffer, and a local of it
// would hold a union value.
union U { float a; int b; };
struct S { U u; float3 v; };
kernel void union_named_field_value_rejected(device S *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    S s = out[i];
    out[i + 1].v = s.v;
}
