// EXPECT: valid
// A struct of a texture and a sampler held by value beside data: a local, a copy, assigned member by member,
// passed by value and by reference through helpers, returned, nested and in an array.
// DISASM: OpImageSampleImplicitLod
#include <metal_stdlib>
using namespace metal;
struct Block { float4 first; };
struct Pair { texture2d<float> image; sampler way; };
struct Bundle { constant Block* block; Pair pair; float scale; Pair both[2]; };
static float4 look(Pair pair, float2 at) { return pair.image.sample(pair.way, at); }
static float4 shade(thread Bundle& b, float2 at) { return look(b.pair, at) * b.scale + b.block->first; }
static Pair combine(Pair imageOf, Pair samplerOf) {
	Pair result;
	result.image = imageOf.image;
	result.way = samplerOf.way;
	return result;
}
static Bundle gather(constant Block* block, Pair pair) { return {block, pair, 2.0, {pair, pair}}; }
fragment float4 f(float4 p [[position]], constant Block& block [[buffer(0)]], texture2d<float> a [[texture(0)]],
		texture2d<float> b [[texture(1)]], sampler s [[sampler(0)]]) {
	Pair first = {a, s};
	Pair second;
	second.image = b;
	second.way = s;
	Bundle bundle = {&block, first, 0.5, {second, first}};
	Bundle copy = bundle;
	copy.pair = combine(second, first);
	Bundle made = gather(&block, second);
	return shade(bundle, p.xy) + shade(copy, p.xy) + shade(made, p.xy) + look(bundle.both[1], p.xy);
}
