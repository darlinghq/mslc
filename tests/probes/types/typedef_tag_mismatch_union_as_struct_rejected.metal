// EXPECT: error use of "X" with tag type that does not match previous declaration
//
// A typedef names a union with "struct". Apple: "use of 'X' with tag type that does not match previous declaration".
union X { int a; };
typedef struct X XS;
kernel void typedef_tag_mismatch_union_as_struct_rejected(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
