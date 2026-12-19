// EXPECT: valid
// DISASM: %ulong_12 = OpConstant %ulong 12
// DISASM: %ulong_16 = OpConstant %ulong 16
// DISASM: %ulong_8 = OpConstant %ulong 8
//
// sizeof and alignof of a compound literal that is not a struct, with and without parentheses around it: the
// operand is the literal, not the type and a brace. Apple: 12, 16, 16, 8.
kernel void compound_literal_sizeof(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = sizeof((int[3]){ 1, 2, 3 }) + sizeof (float4){ 1 } + alignof((float3){ 1 }) + sizeof (float2){ 1 };
}
