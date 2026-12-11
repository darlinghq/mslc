// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
//
// An aligned struct as a field raises the alignment of the outer struct.
struct alignas(16) In { float a; };
struct O { char c; In i; };
static_assert(sizeof(O) == 32, "size");
static_assert(alignof(O) == 16, "align");
kernel void alignas_nested_struct_field(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].i.a;
}
