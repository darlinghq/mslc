// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 1
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 5
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 3 Offset 8
// DISASM-MATCH: OpTypeStruct %uchar %_arr_uchar_uint_4 %uchar %int
// DISASM-MATCH: OpLoad %int %[0-9]+ Aligned 4
// DISASM-MATCH: OpLoad %_arr_uchar_uint_4 %[0-9]+ Aligned 1
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeExtract %uchar %[0-9]+ 0
// DISASM-MATCH-CAPTURED: OpCompositeConstruct %v4uchar $1 %[0-9]+ %[0-9]+ %[0-9]+
// packed on one field moves that field only: the int after it keeps its alignment and its type, and is read as an int.
// The first byte of the packed field is the low byte of its value.
struct F { uchar c; uint a __attribute__((packed)); uchar d; int e; };
struct G { char c; float a __attribute__((packed)), b; };
struct H { char c; float3 v __attribute__((packed)); float w; };
struct FA { char c; float a __attribute__((packed, aligned(2))); };
static_assert(sizeof(F) == 12 && alignof(F) == 4, "packed field");
static_assert(sizeof(G) == 12, "only the declarator that carries it");
static_assert(sizeof(H) == 24 && alignof(H) == 4, "a packed float3 is still 16 bytes");
static_assert(sizeof(FA) == 6 && alignof(FA) == 2, "packed with aligned");
kernel void packed_attribute_field(device int *out [[buffer(0)]], device F *s [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    F f;
    static_assert(alignof(f.a) == 1 && alignof(F::a) == 1 && alignof(f.e) == 4, "alignof of a member");
    out[i] = s[i].e + int(s[i].a);
}
