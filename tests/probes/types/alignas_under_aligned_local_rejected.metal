// EXPECT: error is less than its natural alignment
//
// alignas on a local cannot lower its alignment.

kernel void alignas_under_aligned_local_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(2) float x = 1.0;
    out[i] = x;
}
