// EXPECT: error a string literal is not lowered
// Only an empty asm string is a no-op; any other has instructions to run and is refused.
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	__asm__("nop");
	out[i] = 1.0f;
}
