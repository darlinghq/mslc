// EXPECT: valid
// DISASM: OpCapability MinLod
// DISASM-MATCH: OpImageSampleImplicitLod %v4float %[0-9A-Za-z_]+ %[0-9A-Za-z_]+ Bias %[0-9A-Za-z_]+
// DISASM-MATCH: OpImageSampleExplicitLod %v4float %[0-9A-Za-z_]+ %[0-9A-Za-z_]+ Lod %[0-9A-Za-z_]+
// DISASM-MATCH: OpImageSampleExplicitLod %v4float %[0-9A-Za-z_]+ %[0-9A-Za-z_]+ Grad %[0-9A-Za-z_]+ %[0-9A-Za-z_]+
// DISASM-MATCH: OpImageSampleImplicitLod %v4float %[0-9A-Za-z_]+ %[0-9A-Za-z_]+ MinLod %[0-9A-Za-z_]+
// The options spelled metal::bias, metal::level, metal::gradient2d and metal::min_lod_clamp (as ANGLE writes
// metal::bias) are the options, with no using directive for metal.
#include <metal_stdlib>
fragment metal::float4 hit(metal::texture2d<float> a [[texture(0)]], metal::sampler s [[sampler(0)]]) {
  metal::float4 r = a.sample(s, metal::float2(0.25), metal::bias(1.5));
  r += a.sample(s, metal::float2(0.25), metal::level(1.0));
  r += a.sample(s, metal::float2(0.25), metal::gradient2d(metal::float2(0.1), metal::float2(0.2)));
  r += a.sample(s, metal::float2(0.25), metal::min_lod_clamp(1.0));
  return r;
}
