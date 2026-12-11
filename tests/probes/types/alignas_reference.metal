// EXPECT: valid
// DISASM: OpConvertSToF

kernel void alignas_reference(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    int x = 1;
    alignas(16) thread int &r = x;
    static_assert(alignof(r) == 16, "reference");
    out[i] = float(r);
}
