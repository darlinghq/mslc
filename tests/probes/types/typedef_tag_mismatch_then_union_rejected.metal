// EXPECT: error use of "X" with tag type that does not match previous declaration
//
// A tag a typedef declared with "struct" is defined with "union". Apple: "use of 'X' with tag type that does not match previous declaration".
typedef struct X XS;
union X { int a; };
kernel void typedef_tag_mismatch_then_union_rejected(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
