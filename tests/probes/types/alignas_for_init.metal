// EXPECT: valid
// DISASM: OpLoopMerge
//
// alignas leads the declaration in a for initializer.

kernel void alignas_for_init(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float acc = 0.0;
    for (alignas(16) int k = 0; k < 4; ++k) acc += float(k);
    out[i] = acc;
}
