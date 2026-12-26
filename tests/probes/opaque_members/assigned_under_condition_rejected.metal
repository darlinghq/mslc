// EXPECT: error assigned under a condition or in a loop
#include <metal_stdlib>
using namespace metal;
struct Pair { texture2d<float> image; float scale; };
fragment float4 f(float4 p [[position]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]]) {
	Pair pair = {a, 1.0};
	if (p.x > 1.0) {
		pair.image = b;
	}
	return pair.image.read(uint2(0));
}
