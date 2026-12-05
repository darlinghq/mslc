// The empty asm statement is the empty statement: the module equals the one without it.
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
	out[i] = sum;
}
