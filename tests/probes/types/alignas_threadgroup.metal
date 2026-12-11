// EXPECT: valid
// DISASM: Workgroup

kernel void alignas_threadgroup(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(16) threadgroup float x;
    static_assert(alignof(x) == 16, "threadgroup");
    x = 1.0;
    out[i] = x;
}
