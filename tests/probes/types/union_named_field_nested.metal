// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 8
//
// A struct in a buffer whose field is a struct with a union field, alone and as an array. Apple: sizeof(N) 24.
union U { uint v; int i; };
struct Inner { uint a; U u; };
struct N { Inner in; Inner arr[2]; };
static_assert(sizeof(N) == 24, "size");
kernel void union_named_field_nested(device N *o [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    o[i].in.u.v = o[i].arr[1].u.v + 1u;
    o[i].arr[0].a = uint(o[i].in.u.i);
}
