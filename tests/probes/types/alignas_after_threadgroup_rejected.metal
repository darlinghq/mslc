// EXPECT: error alignas is not valid between the qualifiers and the type, or on a parameter
//
// alignas after an address space qualifier is not accepted.

kernel void alignas_after_threadgroup_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    threadgroup alignas(16) float x;
    x = 1.0;
    out[i] = x;
}
