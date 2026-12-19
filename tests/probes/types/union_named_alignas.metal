// EXPECT: valid
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 16
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 8
//
// alignas on a named union and on one of its members. Apple: sizeof(A) 16, alignof(A) 16, sizeof(M) 8.
union alignas(16) A { float a; int b; };
union M { alignas(8) float a; int b; };
static_assert(sizeof(A) == 16 && alignof(A) == 16, "alignas on the union");
static_assert(sizeof(M) == 8 && alignof(M) == 8, "alignas on a member");
kernel void union_named_alignas(device A *a [[buffer(0)]], device M *m [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    a[i].b = int(a[i].a) + m[i].b;
    m[i].a = 2.0;
}
