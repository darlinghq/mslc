// EXPECT: error is less than its natural alignment
//
// alignas on a field cannot lower its alignment.
struct S { alignas(2) float a; };
kernel void alignas_under_aligned_field_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
