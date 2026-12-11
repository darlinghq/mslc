// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// DISASM-MATCH: OpDecorate %_arr_[A-Za-z_0-9]+ ArrayStride 4
// alignas on an array field aligns the field, not its elements.
struct S { char c; alignas(16) float a[3]; };
struct T { char c; float a alignas(16) [3]; };
static_assert(sizeof(S) == 32, "size");
static_assert(alignof(S) == 16, "align");
static_assert(sizeof(T) == 32, "post-name size");
kernel void alignas_array_field(device float *out [[buffer(0)]], device S *s [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = s[i].a[1];
}
