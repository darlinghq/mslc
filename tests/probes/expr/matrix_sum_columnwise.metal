// EXPECT: valid
// DISASM-MATCH: = OpFAdd %v4float
// DISASM-MATCH: = OpFSub %v4float
// DISASM-MATCH: = OpCompositeConstruct %mat4v4float
//
// matrix + matrix and matrix - matrix are lowered column by column.
kernel void matrix_sum_columnwise(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]],
                                  uint i [[thread_position_in_grid]])
{
    out[i] = (m[0] + m[1]) - m[2];
}
