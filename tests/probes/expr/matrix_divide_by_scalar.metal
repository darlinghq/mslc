// EXPECT: valid
// DISASM-MATCH: = OpFDiv %v3float
//
// matrix / scalar divides each column; the scalar is the matrix's own type, as Apple requires.
kernel void matrix_divide_by_scalar(device float3x3 *out [[buffer(0)]], device const float3x3 *m [[buffer(1)]],
                                    constant float &s [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    out[i] = m[i] / s;
}
