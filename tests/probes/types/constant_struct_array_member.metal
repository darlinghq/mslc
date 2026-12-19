// EXPECT: valid
// DISASM-MATCH: OpConstantComposite %_arr_int_uint_3 %int_1 %int_0 %int_0
//
// A file-scope struct constant with an array member, whose list may stop early. Apple: accepted, the rest zero.
struct S { int b; int a[3]; float2 v[2]; };
constant S g = { 5, { 1 }, { float2(1, 2) } };
kernel void constant_struct_array_member(device S *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = g;
    out[i].b = g.b;
}
