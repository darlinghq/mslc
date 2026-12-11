// EXPECT: error an attribute between "struct" and the name of a struct is not lowered
//
// __attribute__((aligned(16))) is not lowered. Apple accepts it; mslc is deliberately stricter and refuses it instead of ignoring it.
struct __attribute__((aligned(16))) S { float a; };
kernel void alignas_gnu_attribute_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
