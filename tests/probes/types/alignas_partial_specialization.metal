// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 32
//
// A partial specialization carries its own alignas.
template <typename T, typename U> struct alignas(16) P { T v; };
template <typename T> struct alignas(32) P<T, int> { T v; };
struct O { char c; P<float, int> p; };
static_assert(alignof(P<float, float>) == 16, "primary");
static_assert(alignof(P<float, int>) == 32, "partial");
static_assert(sizeof(O) == 64, "outer");
kernel void alignas_partial_specialization(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].p.v;
}
