// EXPECT: valid
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeConstruct %v4uchar %[0-9]+ %[0-9]+ %[0-9]+ %[0-9]+[^a-zA-Z]+(%[0-9]+) = OpCompositeConstruct %v4uchar
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeExtract %uchar %[0-9]+ 0
// DISASM-CAPTURE: (%[0-9]+) = OpCompositeExtract %uchar %[0-9]+ 4
// DISASM-MATCH-CAPTURED: $1 = OpCompositeConstruct %v4uchar $3 
// DISASM-MATCH-CAPTURED: $2 = OpCompositeConstruct %v4uchar $4 
// DISASM-CAPTURE: (%[0-9]+) = OpBitcast %uint %[0-9]+[^a-zA-Z]+(%[0-9]+) = OpBitcast %uint
// DISASM-MATCH-CAPTURED: $5 = OpBitcast %uint $1
// DISASM-MATCH-CAPTURED: $6 = OpBitcast %uint $2
// DISASM-MATCH-CAPTURED: OpCompositeConstruct %v2uint $5 $6
// The eight bytes of an unaligned long are read as two words, the first four bytes being the low word.
struct __attribute__((packed)) L { uchar c; long l; };
kernel void packed_attribute_long_word_order(device long *out [[buffer(0)]], device L *s [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = s[i].l;
}
