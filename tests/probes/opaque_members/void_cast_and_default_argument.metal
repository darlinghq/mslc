// EXPECT: valid
// "(void)s;" on a struct of textures, and a helper that takes one and has a default argument.
// DISASM: OpImageSampleImplicitLod
#include <metal_stdlib>
using namespace metal;
struct Source { texture2d<half> tex; sampler smp; };
struct Globals { Source source; };
static half4 look(Source source, float2 at, float bias_by = -0.5) {
	return source.tex.sample(source.smp, at, bias(bias_by));
}
fragment half4 f(texture2d<half> t [[texture(0)]], sampler s [[sampler(0)]]) {
	Globals g{{t, s}};
	(void)g;
	(void)g.source;
	return look(g.source, float2(0.5)) + look(g.source, float2(0.25), 0.5);
}
