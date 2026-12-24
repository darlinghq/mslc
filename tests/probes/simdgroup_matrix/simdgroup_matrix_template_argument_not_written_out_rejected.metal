// EXPECT: error is lowered only with T written float, half or bfloat
// Apple accepts a typedef for the element type; the template-id is resolved from its tokens here.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* a [[buffer(0)]], device float* o [[buffer(1)]]) {
	typedef float real;
	simdgroup_matrix<real, 8, 8> m;
}
