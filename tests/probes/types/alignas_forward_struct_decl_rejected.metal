// EXPECT: error without a body
//
// A forward declaration has no body to align. Apple accepts this; mslc is deliberately stricter and refuses it.
struct alignas(16) Fwd;
kernel void alignas_forward_struct_decl_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
