// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 4
struct Fwd;
struct Fwd { float a; };
struct alignas(Fwd) Same { float a; };
struct O { char c; alignas(Fwd) float f; };
static_assert(alignof(Same) == 4, "type-id");
kernel void alignas_type_id_after_definition(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].f;
}
