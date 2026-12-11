// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 32
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 48
// An empty struct is 1 byte; alignas(16) makes it a 16 byte object with array stride 16.
struct Emp {};
struct alignas(16) Emp16 {};
static_assert(sizeof(Emp) == 1, "plain");
static_assert(sizeof(Emp16) == 16, "size");
static_assert(alignof(Emp16) == 16, "align");
static_assert(sizeof(Emp16[3]) == 48, "array");
struct W { char c; Emp16 e; char d; };
static_assert(sizeof(W) == 48, "outer");
kernel void alignas_empty_struct(device float *out [[buffer(0)]], device W *w [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = float(sizeof(w[i]));
}
