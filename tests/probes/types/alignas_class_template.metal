// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
template <typename T> struct alignas(16) Box { T v; };
template <> struct alignas(32) Box<int> { int v; };
struct O { char c; Box<float> b; };
static_assert(alignof(Box<float>) == 16, "primary");
static_assert(alignof(Box<int>) == 32, "specialization");
static_assert(sizeof(Box<int>) == 32, "specialization size");
static_assert(sizeof(O) == 32, "outer");
kernel void alignas_class_template(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].b.v;
}
