// EXPECT: valid
// DISASM: OpFAdd
//
// alignas leads an auto local; a pointer auto local takes alignas(8), its own alignment.

kernel void alignas_auto(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(16) auto a = 1.0f;
    alignas(8) auto p = out + i;
    out[i] = a + *p;
}
