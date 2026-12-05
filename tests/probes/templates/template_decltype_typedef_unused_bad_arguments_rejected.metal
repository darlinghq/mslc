// EXPECT: error at line 7 does not name an entry-point template that these arguments fully specify
// Apple rejects a decltype(k<...>) that no specialisation fits, even when the typedef is never used.
#include <metal_stdlib>
using namespace metal;
template <typename T, short F>
kernel void k(device T* out [[buffer(0)]]) { out[0] = (T)F; }
typedef decltype(k<float>) k_t;
kernel void z(device int* o [[buffer(0)]]) { o[0] = 1; }
