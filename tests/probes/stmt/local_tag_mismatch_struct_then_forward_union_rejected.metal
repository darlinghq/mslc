// EXPECT: error use of "U" with tag type that does not match previous declaration
//
// A block's tag defined with "struct", declared again with "union". Apple: "use of 'U' with tag type that does not match previous
// declaration".
kernel void local_tag_mismatch_struct_then_forward_union_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct U { int b; }; union U;
    out[i] = 1;
}
