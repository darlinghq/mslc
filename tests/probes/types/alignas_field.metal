// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 0 Offset 0
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 32
struct S { float a; alignas(16) float b; float c alignas(32); };
static_assert(alignof(S) == 32, "align");
static_assert(sizeof(S) == 64, "size");
kernel void alignas_field(device float *out [[buffer(0)]], device S *s [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = s[i].b + s[i].c;
}
