// EXPECT: error is an element or member that a mutable reference could bind
// "*e.texture" names a descriptor only once the member was assigned one. Here it never was, so it is not a
// resource, and a "thread Texture &" helper still refuses it when choosing among overloads.
#include <metal_stdlib>
using namespace metal;
struct TextureEnv {
	thread texture2d<float>* texture;
};
template <typename Texture>
float4 read_it(thread Texture& texture, float2 coord) { return float4(coord, 0.0f, 1.0f); }
fragment float4 frag(float4 pos [[position]])
{
	TextureEnv e;
	return read_it(*e.texture, pos.xy);
}
