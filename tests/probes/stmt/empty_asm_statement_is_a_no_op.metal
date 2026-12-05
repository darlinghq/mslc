// EXPECT: valid
// An asm statement with an empty string and no operands (a compiler barrier, which ANGLE writes at the top of
// a loop body) is accepted and lowers to nothing.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	float sum = 0.0f;
	int n = 0;
	while (n < 8) {
		__asm__("");
		sum += float(n);
		++n;
	}
	asm("");
	__asm("");
	out[i] = sum;
}
