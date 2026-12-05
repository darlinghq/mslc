// EXPECT: error ++ and -- do not apply to a matrix
//
// Apple rejects this on a matrix.
kernel void matrix_pre_decrement_rejected(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    float4x4 x = m[i];
    --x;
    out[i] = x;
}
