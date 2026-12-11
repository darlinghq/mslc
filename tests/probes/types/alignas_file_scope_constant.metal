// EXPECT: valid
// DISASM: OpFAdd
alignas(16) constant float kA = 1.0;
constant float kB alignas(16) = 2.0;
static_assert(alignof(kA) == 16, "leading");
static_assert(alignof(kB) == 16, "post-name");
kernel void alignas_file_scope_constant(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = kA + kB;
}
