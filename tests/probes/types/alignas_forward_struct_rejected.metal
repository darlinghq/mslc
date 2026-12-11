// EXPECT: error alignas of the incomplete type "Fwd"
//
// alignas of a struct that is never defined.
struct Fwd;
struct alignas(Fwd) S { float a; };
kernel void alignas_forward_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
