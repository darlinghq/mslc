// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 32
// struct alignas(16) raises the alignment and, through the size rounding, the array stride.
struct alignas(16) S { float a; };
struct O { char c; S s; };
static_assert(sizeof(S) == 16, "size");
static_assert(alignof(S) == 16, "align");
static_assert(sizeof(O) == 32, "outer");
static_assert(sizeof(S[3]) == 48, "stride");
kernel void alignas_struct(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].s.a;
}
