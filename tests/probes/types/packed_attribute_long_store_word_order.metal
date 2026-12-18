// EXPECT: valid
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeExtract %uint %[0-9]+ 0[^a-zA-Z]+(%[0-9]+) = OpBitcast %v4uchar %[0-9]+[^a-zA-Z]+(%[0-9]+) = OpCompositeExtract %uchar
// DISASM-MATCH-CAPTURED: $2 = OpBitcast %v4uchar $1
// DISASM-MATCH-CAPTURED: $3 = OpCompositeExtract %uchar $2 0
// DISASM-MATCH-CAPTURED: OpCompositeConstruct %_arr_uchar_uint_8 $3 
// An unaligned long is stored as two words, the low word's bytes first.
struct __attribute__((packed)) L { uchar c; long l; };
kernel void packed_attribute_long_store_word_order(device const long *in [[buffer(0)]], device L *s [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    s[i].l = in[i];
}
