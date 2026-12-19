// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 16
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 4 Offset 44
//
// A union as a field of a struct in a buffer, alone, with alignas and as an array; so is a struct with an anonymous
// union. Apple: sizeof(S) 48, sizeof(T) 40.
union U { uint u; int i; };
union alignas(16) A { uint u; int i; };
struct W { uint c; union { uint2 v; uint first; }; };
struct S { uint head; U one; A wide; U many[3]; uint tail; };
struct T { uint head; W w[2]; };
static_assert(sizeof(S) == 48 && sizeof(T) == 40, "size");
kernel void union_named_field(device S *s [[buffer(0)]], device T *t [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    s[i].one.i = int(s[i].wide.u) + s[i].many[2].i;
    s[i].tail = t[i].w[1].first + t[i].w[0].v.y;
    s[i + 1] = s[i];
}
