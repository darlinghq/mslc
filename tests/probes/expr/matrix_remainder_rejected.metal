// EXPECT: error only *, + and - between matrices
//
// Apple rejects this on a matrix.
kernel void matrix_remainder_rejected(device float4x4 *out [[buffer(0)]], device const float4x4 *m [[buffer(1)]],
  device const half4x4 *h [[buffer(2)]], constant float &s [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    float4x4 x = m[i];
    x = x % s;
    out[i] = x;
}
