// EXPECT: error indexed by a constant only
#include <metal_stdlib>
using namespace metal;
struct Pair { texture2d<float> image; float scale; };
fragment float4 f(float4 p [[position]], texture2d<float> a [[texture(0)]]) {
	Pair both[2] = {{a, 1.0}, {a, 2.0}};
	return both[int(p.x) % 2].image.read(uint2(0));
}
