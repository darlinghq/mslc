// EXPECT: error use of "U" with tag type that does not match previous declaration
//
// A block's tag declared with "struct", defined with "union". Apple: "use of 'U' with tag type that does not match previous
// declaration".
kernel void local_tag_mismatch_forward_struct_then_union_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct U; union U { int b; };
    out[i] = 1;
}
