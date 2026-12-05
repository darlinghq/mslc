// EXPECT: error operator /= takes a scalar on the right of a matrix (or, for
//
// Apple rejects this on a matrix.
kernel void compound_matrix_divide_by_matrix_rejected(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]],
  device const half4x4 *h [[buffer(2)]], constant float &s [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    float4x4 x = m[i];
    x /= m[0];
    out[i] = x;
}
