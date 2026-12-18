// EXPECT: valid
// DISASM-MATCH: OpBitcast %half %[0-9]+
// DISASM-MATCH: OpBitcast %float %[0-9]+
// DISASM-MATCH: OpBitcast %long %[0-9]+
// DISASM-MATCH: OpBitcast %v2uint %[0-9]+
// DISASM-MATCH: OpBitcast %v4uchar %[0-9]+
// DISASM-MATCH: OpBitcast %v2uchar %[0-9]+
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 7 Offset 32
// DISASM-NOT: OpLoad %float
// DISASM-MATCH: OpLoad %_arr_uchar_uint_3[_0-9]* %[0-9]+ Aligned 1
// DISASM-NO-MATCH: OpLoad %_arr_uchar_uint_3[_0-9]* %[0-9]+ Aligned [^1]
// DISASM-NOT: OpLoad %half
// DISASM-NOT: OpLoad %long
// Every width an unaligned member can have: the bytes become the value through one OpBitcast from a vector of
// bytes (two words for eight bytes), and the value becomes bytes the same way. A bool is a byte anywhere.
struct __attribute__((packed)) M { uchar c; bool b; half h; packed_float3 pf; float f; bool3 b3; half3 h3; long l; char2 k; };
static_assert(sizeof(M) == 42, "Apple's size");
kernel void packed_attribute_scalar_widths(device M *m [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    m[i].h += 1.0h;
    m[i].f = m[i].pf.y;
    m[i].pf.z = m[i].f;
    m[i].l -= 7;
    m[i].h3 = m[i].h3.zyx;
    m[i].b = m[i].b3.y; m[i].b3 = !m[i].b3;
    m[i].k = m[i].k.yx;
}
