// EXPECT: error belongs to a reference parameter
#include <metal_stdlib>
using namespace metal;
struct Pair { texture2d<float> image; float scale; };
static void put(thread Pair& pair, texture2d<float> t) { pair.image = t; }
fragment float4 f(texture2d<float> a [[texture(0)]]) {
	Pair pair = {a, 1.0};
	put(pair, a);
	return pair.image.read(uint2(0));
}
