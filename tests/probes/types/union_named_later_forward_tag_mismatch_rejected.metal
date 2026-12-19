// EXPECT: error use of "U" with tag type that does not match previous declaration
//
// The same after the definition. Apple refuses it with the same error.
struct U { float a; int b; };
union U;
kernel void union_named_later_forward_tag_mismatch_rejected(device U *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i].a = 1;
}
