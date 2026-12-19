// EXPECT: error a union nested in a union of "U" is not lowered
//
// mslc is stricter than Apple, which accepts an anonymous union inside a union.
union U { union { float a; int b; }; float2 c; };
kernel void union_named_nested_union_rejected(device U *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i].a = 1;
}
