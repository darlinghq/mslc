// EXPECT: valid
// Apple takes a float, half or int beside a bfloat in a relational function.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]], device half* h [[buffer(2)]]) {
	o[0] = isordered(a[0], o[1]) + isunordered(a[0], h[0]) + isordered(a[0], 1);
}
