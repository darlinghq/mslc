// EXPECT: valid
// DISASM-MATCH: OpCompositeExtract %int %[0-9]+ 1
//
// A member of a struct member of a file-scope constant: the constant is a value, so each step takes a field of a
// value. Apple: accepted.
struct I { int x; int y; };
struct M { I i; int a; };
struct S { M m; int b; };
constant S g = { { { 1, 2 }, 3 }, 4 };
kernel void constant_struct_nested_member(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = g.m.i.y + g.m.a + g.b;
}
