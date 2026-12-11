// EXPECT: error power of 2
//
// A negative alignment is not a power of 2.
struct alignas(-16) S { float a; };
kernel void alignas_negative_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
