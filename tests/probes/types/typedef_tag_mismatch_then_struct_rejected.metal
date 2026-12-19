// EXPECT: error use of "X" with tag type that does not match previous declaration
//
// A tag a typedef declared with "union" is defined with "struct". Apple: "use of 'X' with tag type that does not match previous declaration".
typedef union X XS;
struct X { int a; };
kernel void typedef_tag_mismatch_then_struct_rejected(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
