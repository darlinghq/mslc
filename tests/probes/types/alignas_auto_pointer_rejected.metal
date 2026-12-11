// EXPECT: error is less than the minimum alignment 8
//
// A pointer local has alignment 8, so alignas(4) auto p is under it.

kernel void alignas_auto_pointer_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(4) auto p = out + i;
    out[i] = *p;
}
