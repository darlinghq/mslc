// EXPECT: valid
// DISASM: OpImageSampleImplicitLod
// A helper that takes "thread Texture &" and "thread sampler const &" is called with "*env.texture" and
// "*env.sampler", where env is a struct of pointers to a texture and a sampler. The dereferenced member is a
// resource, not an element or a vector component, so the call is not refused when choosing among overloads.
#include <metal_stdlib>
using namespace metal;
template <typename T>
struct TextureEnv {
	thread T* texture;
	thread sampler* smp;
};
struct TextureEnvs {
	TextureEnv<texture2d<float>> tex0;
};
#define SAMPLE(env, ...) sample_impl(*env.texture, *env.smp, __VA_ARGS__)
template <typename Texture>
float4 sample_impl(thread Texture& texture, thread sampler const& smp, float2 coord, float amount)
{
	return texture.sample(smp, coord, bias(amount));
}
template <typename T>
thread T* addressof(thread T& ref)
{
	return &ref;
}
float4 shade(thread TextureEnvs& envs, float2 coord)
{
	return SAMPLE(envs.tex0, coord, -0.5f);
}
fragment float4 frag(float4 pos [[position]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]])
{
	TextureEnvs envs;
	envs.tex0.texture = addressof(t);
	envs.tex0.smp = addressof(s);
	return shade(envs, pos.xy);
}
