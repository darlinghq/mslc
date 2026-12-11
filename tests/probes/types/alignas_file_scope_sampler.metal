// EXPECT: valid
// DISASM: OpTypeSampler
//
// alignas is accepted on file-scope samplers, both leading and after the name.
#include <metal_stdlib>
using namespace metal;
alignas(16) constexpr sampler smp(coord::normalized);
constexpr sampler smp2 alignas(16) (coord::pixel);
kernel void alignas_file_scope_sampler(device float *out [[buffer(0)]], texture2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = t.sample(smp, float2(0.5)).x + t.sample(smp2, float2(1.0)).x;
}
