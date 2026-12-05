// EXPECT: valid
// DISASM-MATCH: OpCompositeExtract %v4float %[0-9]+ 1.*OpCompositeExtract %v4float %[0-9]+ 1
// DISASM-MATCH: OpCompositeExtract %v4float %[0-9]+ 2.*OpCompositeExtract %v4float %[0-9]+ 2
//
// Each column of the right operand is extracted by its own index (a lowering that read column 0 for every
// column is valid SPIR-V and wrong).
kernel void matrix_sum_columns_by_index(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]],
                                        uint i [[thread_position_in_grid]])
{
    out[i] = m[0] + m[1];
}
