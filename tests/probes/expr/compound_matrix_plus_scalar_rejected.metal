// EXPECT: error a matrix is added to or subtracted from a matrix of the same type only
//
// Apple rejects this on a matrix.
kernel void compound_matrix_plus_scalar_rejected(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]],
  device const half4x4 *h [[buffer(2)]], constant float &s [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    float4x4 x = m[i];
    x += 2.0f;
    out[i] = x;
}
