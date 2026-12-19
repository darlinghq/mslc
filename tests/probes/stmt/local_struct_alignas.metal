// EXPECT: valid
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 32
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
//
// alignas on a struct defined in a block and on one of its fields, seen through a buffer pointer of that type.
// Apple: sizeof(A) 16, alignof(a) 16, sizeof(F) 32.
kernel void local_struct_alignas(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct alignas(16) A { float a; };
    struct F { float a; alignas(16) float b; };
    A a = { 1.0 };
    static_assert(sizeof(A) == 16 && alignof(a) == 16, "alignas on the struct");
    static_assert(sizeof(F) == 32, "alignas on a field");
    device F *p = (device F *)out;
    out[i] = a.a + p[1].b;
}
