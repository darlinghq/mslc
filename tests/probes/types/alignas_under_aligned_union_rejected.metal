// EXPECT: error is less than its natural alignment
//
// alignas(2) on an anonymous union holding a float is under its alignment.
struct S { union alignas(2) { float f; int i; }; };
kernel void alignas_under_aligned_union_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
