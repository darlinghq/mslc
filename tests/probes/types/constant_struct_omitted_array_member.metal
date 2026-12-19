// EXPECT: valid
// DISASM-MATCH: OpConstantNull %_arr_uint_uint_3
// DISASM-MATCH: OpConstantNull %_arr__struct_[0-9]+_uint_2
//
// A struct constant whose list leaves out an array member, gives it an empty list, or stops short inside a
// two-dimensional one: what is left out is zero, of the member's own array type. Apple: accepted.
struct In { uint x; uint y; };
struct S { uint b; uint a[3]; In m[2]; uint t; uint c[3][2]; };
constant S none = { 1 };
constant S some = { 1, {}, { { 2, 3 } }, 4, { { 5, 6 } } };
kernel void constant_struct_omitted_array_member(device S *o [[buffer(0)]])
{
    o[0] = none;
    o[1] = some;
}
