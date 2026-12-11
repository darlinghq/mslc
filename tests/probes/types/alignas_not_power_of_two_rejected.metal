// EXPECT: error power of 2
//
// An alignment that is not a power of 2 is an error.
struct alignas(3) S { float a; };
kernel void alignas_not_power_of_two_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
