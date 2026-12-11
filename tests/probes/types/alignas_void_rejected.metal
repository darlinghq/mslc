// EXPECT: error alignas of the incomplete type "void"
//
// alignas(void) names an incomplete type.
struct alignas(void) S { float a; };
kernel void alignas_void_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
