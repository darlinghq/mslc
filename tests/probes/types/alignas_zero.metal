// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 4
//
// alignas(0) has no effect.
struct alignas(0) Z { float a; };
struct O { char c; Z z; };
static_assert(alignof(Z) == 4, "struct");
static_assert(sizeof(O) == 8, "outer");
kernel void alignas_zero(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    alignas(0) int y = 1;
    static_assert(alignof(y) == 4, "local");
    out[i] = o[i].z.a + float(y);
}
