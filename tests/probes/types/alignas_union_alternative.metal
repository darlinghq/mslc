// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 8
//
// struct alignas(8) inside a union aligns that alternative as a whole: a and b stay one byte apart.
struct B { char c; union { struct alignas(8) { char a; char b; }; short s; }; };
static_assert(alignof(B) == 8, "align");
static_assert(sizeof(B) == 16, "size");
kernel void alignas_union_alternative(device float *out [[buffer(0)]], device B *b [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = float(b[i].a) + float(b[i].b);
}
