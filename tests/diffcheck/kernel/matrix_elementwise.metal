// Matrix + and - between matrices of one type, matrix / scalar, and the compound forms,
// read back by value (column-major: a transposed lowering would differ).
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=8 seed=1 cases=6 elems=128
kernel void matrix_elementwise(device float3x2 *out [[buffer(0)]], device const float3x2 *a [[buffer(1)]],
                               device const float3x2 *b [[buffer(2)]], device const half4x3 *h [[buffer(3)]],
                               device float4x4 *wide [[buffer(4)]], constant float &s [[buffer(5)]],
                               device half4x3 *hout [[buffer(6)]], uint i [[thread_position_in_grid]])
{
    float3x2 x = a[i] + b[i];
    float3x2 y = a[i] - b[i];
    float3x2 z = (a[i] / s);
    float3x2 w = a[i];
    w += b[i];
    w -= y;
    w /= 3;
    out[i * 4 + 0] = x;
    out[i * 4 + 1] = y;
    out[i * 4 + 2] = z;
    out[i * 4 + 3] = w;
    wide[i] = float4x4(float4(a[i][0], b[i][1]), float4(a[i][2], a[i][0]), float4(b[i][0], b[i][2]), float4(s))
            + float4x4(float4(1.0f), float4(2.0f), float4(3.0f), float4(4.0f));
    half4x3 hh = h[i] - h[i + 1];
    hh /= half(2);
    hout[i] = hh + h[i];
}
