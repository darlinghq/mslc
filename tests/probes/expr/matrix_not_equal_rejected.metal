// EXPECT: error only *, + and - between matrices
//
// Apple rejects != between matrices.
kernel void matrix_not_equal_rejected(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    out[i] = (m[0] != m[1]) ? m[2] : m[3];
}
