// EXPECT: error use of "U" with tag type that does not match previous declaration
//
// A block's tag declared with "union", defined with "struct". Apple: "use of 'U' with tag type that does not match previous
// declaration".
kernel void local_tag_mismatch_forward_union_then_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    union U; struct U { int b; };
    out[i] = 1;
}
