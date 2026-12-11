// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
typedef struct alignas(16) Tag { float a; } Alias;
typedef struct alignas(32) { float a; } Anon;
struct O { char c; Alias s; };
static_assert(alignof(Alias) == 16, "tag");
static_assert(alignof(Tag) == 16, "tag name");
static_assert(alignof(Anon) == 32, "anonymous");
static_assert(sizeof(O) == 32, "outer");
kernel void alignas_typedef_struct(device float *out [[buffer(0)]], device O *o [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = o[i].s.a;
}
