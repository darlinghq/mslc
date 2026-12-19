// EXPECT: error use of "X" with tag type that does not match previous declaration
//
// A typedef names an enum with "struct". Apple: "use of 'X' with tag type that does not match previous declaration".
enum X { a };
typedef struct X XS;
kernel void typedef_tag_mismatch_enum_as_struct_rejected(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
