// EXPECT: error use of "U" with tag type that does not match previous declaration
//
// A tag declared with "struct" and defined with "union". Apple: "use of 'U' with tag type that does not match
// previous declaration".
struct U;
union U { float a; int b; };
kernel void union_named_forward_tag_mismatch_rejected(device U *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i].a = 1;
}
