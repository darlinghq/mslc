// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// union alignas raises the alignment of the whole union; struct alignas inside it aligns that alternative.
struct A { char c; union alignas(16) { float f; int i; }; };
struct B { char c; union { struct alignas(16) { char a; char b; }; int i; }; };
static_assert(alignof(A) == 16, "union");
static_assert(sizeof(A) == 32, "union size");
static_assert(alignof(B) == 16, "struct in union");
static_assert(sizeof(B) == 32, "struct in union size");
kernel void alignas_anonymous_union(device float *out [[buffer(0)]], device A *pa [[buffer(1)]], device B *pb [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = pa[i].f + float(pb[i].a);
}
