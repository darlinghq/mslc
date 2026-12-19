// EXPECT: valid
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 16
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 8
//
// A named union is a struct whose members lie over one another, lowered where an anonymous union is: in a buffer,
// member by member. Apple: sizeof(U) 16, alignof(U) 16, sizeof(V) 6, sizeof(P) 8, sizeof(E) 1.
union U { float3 a; int b; uint c; };
union V { char c[5]; short s; };
union P { struct { float x; float y; }; float2 v; };
union E {};
union Fwd;
union Fwd { float a; int b; };
static_assert(sizeof(U) == 16 && alignof(U) == 16, "widest member");
static_assert(sizeof(V) == 6 && alignof(V) == 2, "padded to the alignment");
static_assert(sizeof(P) == 8, "anonymous struct alternative");
static_assert(sizeof(E) == 1, "empty");
kernel void union_named_buffer(device U *u [[buffer(0)]], device P *p [[buffer(1)]], device const Fwd *f [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    u[i].b = int(u[i].c) + f[i].b;
    p[i].y = p[i].v.x + u[i].a.z + f[i].a;
    u[i + 1] = u[i];
}
