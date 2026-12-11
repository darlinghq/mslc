// EXPECT: error exceeds
//
// alignas above 1073741824 is rejected with the bound, not folded. Apple accepts it; mslc is deliberately stricter because offsets are 32-bit.
struct alignas(2147483648) S { float a; };
kernel void alignas_too_large_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
