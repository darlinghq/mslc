// EXPECT: valid
// DISASM: OpEntryPoint
//
// alignas on one field of a struct inside an anonymous union places that field and sizes the alternative.
struct B { char c; union { struct { char a; alignas(8) char b; }; int i; }; };
static_assert(alignof(B) == 8, "align");
static_assert(sizeof(B) == 24, "size");
kernel void alignas_union_struct_inner_field(device float *out [[buffer(0)]], device B *b [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = float(b[i].a) + float(b[i].b);
}
