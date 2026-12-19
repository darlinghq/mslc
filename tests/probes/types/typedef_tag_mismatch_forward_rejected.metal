// EXPECT: error use of "X" with tag type that does not match previous declaration
//
// A typedef names a declared struct with "union". Apple: "use of 'X' with tag type that does not match previous declaration".
struct X;
typedef union X XU;
kernel void typedef_tag_mismatch_forward_rejected(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
