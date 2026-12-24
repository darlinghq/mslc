// EXPECT: error a call of max with a bfloat and no float argument is ambiguous
// Apple: call to 'max' is ambiguous. abs, min, clamp, max3 and median3 have integer overloads too.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]]) { o[0] = max(a[0], a[1]); }
