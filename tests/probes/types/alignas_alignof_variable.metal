// EXPECT: valid
// DISASM: OpFAdd
// alignof(var) folds to the alignas of the declared object, and an unaligned local hides an aligned global.
alignas(32) constant float g = 1.0;
static_assert(alignof(g) == 32, "global");
kernel void alignas_alignof_variable(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float h = 1.0;
    alignas(16) float a = 2.0;
    static_assert(alignof(a) == 16, "local");
    {
        float g = 3.0;
        static_assert(alignof(g) == 4, "shadow");
        out[i] = g + h;
    }
    out[i] += a + g;
}
