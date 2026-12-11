// EXPECT: valid
// DISASM: SpecId
//
// alignas leading a [[function_constant]] file-scope constant.
alignas(16) constant float kScale [[function_constant(0)]];
static_assert(alignof(kScale) == 16, "align");
kernel void alignas_function_constant(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = kScale;
}
