// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 1
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 5
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeExtract %uchar %[0-9]+ 0
// DISASM-MATCH-CAPTURED: OpCompositeConstruct %_arr_uchar_uint_4 $1 %[0-9]+ %[0-9]+ %[0-9]+
// packed on a class template applies to every instance, as in Apple (TP<float> is 5 bytes, TP<float4> 17), and on
// an explicit specialization. The low byte of a stored value is the first byte written.
template <typename T> struct __attribute__((packed)) TP { char c; T a; };
template <typename T> struct TS { char c; T a; };
template <> struct __attribute__((packed)) TS<int> { char c; int a; };
static_assert(sizeof(TP<float>) == 5 && sizeof(TP<float4>) == 17 && alignof(TP<float4>) == 1, "instances");
static_assert(sizeof(TS<int>) == 5 && sizeof(TS<float>) == 8, "specialization");
kernel void packed_attribute_class_template(device TP<float> *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = float(i);
}
