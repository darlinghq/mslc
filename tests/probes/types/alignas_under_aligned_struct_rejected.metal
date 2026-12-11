// EXPECT: error is less than its natural alignment
//
// alignas below the natural alignment of the struct is an error.
struct alignas(2) S { float a; };
kernel void alignas_under_aligned_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
