// EXPECT: valid
// A fragment function whose [[stage_in]] struct has no members, as generated shaders declare one when the
// vertex function passes nothing on.
// DISASM: OpConstantNull
#include <metal_stdlib>
using namespace metal;
struct Inputs {};
fragment float4 f(Inputs in [[stage_in]]) {
	(void)in;
	return float4(1);
}
