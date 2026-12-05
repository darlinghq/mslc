// EXPECT: valid
// DISASM-MATCH: = OpFAdd %v2float
// DISASM-MATCH: = OpFSub %v2float
// DISASM-MATCH: = OpFDiv %v2float
//
// m += n, m -= n and m /= 2 (the scalar converts to the matrix's type, as for *=).
kernel void compound_matrix_sum_divide(device float3x2 *out [[buffer(0)]], device const float3x2 *m [[buffer(1)]],
                                       uint i [[thread_position_in_grid]])
{
    float3x2 x = out[i];
    x += m[0];
    x -= m[1];
    x /= 2;
    out[i] = x;
}
