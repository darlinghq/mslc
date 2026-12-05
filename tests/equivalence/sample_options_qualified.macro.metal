// Every sample option written with its metal:: qualifier is the option itself.
#include <metal_stdlib>
fragment metal::float4 hit(metal::texture2d<float> a [[texture(0)]], metal::texture3d<float> c [[texture(1)]],
	metal::texturecube<float> d [[texture(2)]], metal::sampler s [[sampler(0)]]) {
  metal::float4 r = a.sample(s, metal::float2(0.25), metal::bias(1.5));
  r += a.sample(s, metal::float2(0.25), metal::level(1.0));
  r += a.sample(s, metal::float2(0.25), metal::gradient2d(metal::float2(0.1), metal::float2(0.2)));
  r += c.sample(s, metal::float3(0.5), metal::gradient3d(metal::float3(0.1), metal::float3(0.2)));
  r += d.sample(s, metal::float3(1, 0, 0), metal::gradientcube(metal::float3(0.1), metal::float3(0.2)));
  r += a.sample(s, metal::float2(0.25), metal::min_lod_clamp(1.0));
  r += a.sample(s, metal::float2(0.25), metal::bias(0.5), metal::min_lod_clamp(2.0));
  return r;
}
