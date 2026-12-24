// EXPECT: error a call of abs with a bfloat and no float argument is ambiguous
// Apple: call to 'abs' is ambiguous; fabs takes it.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]]) { o[0] = abs(a[0]); }
