// EXPECT: error points at float2[4]
// A thread array<float2, 4>* cannot be initialized from &arr of array<float2, 3>.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float2* out [[buffer(0)]]) {
    thread array<float2, 3> a = array<float2, 3>{float2(1.0f), float2(2.0f), float2(3.0f)};
    thread array<float2, 4>* p = &a;
    out[0] = (*p)[0];
}
