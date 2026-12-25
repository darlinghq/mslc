// EXPECT: valid
// A texture sampled through a constexpr sampler with coord::pixel is read at its base level only, and Vulkan needs a
// single-level image view for an unnormalized sampler, so the reflection entry of that texture says
// "pixel_sampled": true, for the host to bind a view of its first level. The texture sampled through a normalized
// sampler gets no such key.
// REFLECT: "metal_index": 0, "descriptor": { "set": 1, "binding": 0 }, "texture_access": "Sample", "param_index": 1, "name": "image", "pixel_sampled": true }
// REFLECT-COUNT: 1 "pixel_sampled"
// REFLECT: "name": "other" }
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; };
fragment float4 f(Out in [[stage_in]], texture2d<float> image [[texture(0)]], texture2d<float> other [[texture(1)]]) {
  constexpr sampler texels(coord::pixel, filter::nearest, address::clamp_to_edge);
  constexpr sampler smooth(filter::linear);
  return image.sample(texels, in.position.xy) + other.sample(smooth, float2(0.5));
}
