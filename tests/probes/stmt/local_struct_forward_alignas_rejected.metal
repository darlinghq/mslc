// EXPECT: error alignas on the declaration of "F" without a body
//
// mslc is stricter than Apple, which accepts alignas on a block's forward declaration.
kernel void local_struct_forward_alignas_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct alignas(16) F;
    out[i] = 1;
}
