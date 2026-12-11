// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
//
// Several alignas specifiers combine by taking the largest, whatever their order.
struct alignas(4) alignas(16) M { float a; };
struct alignas(16) alignas(4) M2 { float a; };
struct O { char c; M m; };
static_assert(alignof(M) == 16, "max");
static_assert(alignof(M2) == 16, "max, reversed");
static_assert(sizeof(O) == 32, "outer");
kernel void alignas_combine_by_max(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    alignas(4) alignas(16) float f = o[i].m.a;
    static_assert(alignof(f) == 16, "local max");
    alignas(16) float f2 alignas(4) = 0.0;
    static_assert(alignof(f2) == 16, "leading and post-name, reversed");
    alignas(4) float f3 alignas(16) = 0.0;
    static_assert(alignof(f3) == 16, "leading and post-name");
    out[i] = f + f2 + f3;
}
