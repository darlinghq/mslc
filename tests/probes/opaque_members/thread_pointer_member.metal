// EXPECT: valid
// A thread pointer beside a value in a struct: a write through it reaches the variable it points at.
#include <metal_stdlib>
using namespace metal;
struct Counter { thread int* total; int step; };
static void advance(Counter c) { *c.total += c.step; }
kernel void k(device int* out [[buffer(0)]]) {
	int total = 1;
	Counter c = {&total, 2};
	advance(c);
	advance(c);
	out[0] = total;
}
