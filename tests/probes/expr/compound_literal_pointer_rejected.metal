// EXPECT: error a compound literal of a pointer
//
// mslc is stricter than Apple, which accepts a compound literal of a pointer.
kernel void compound_literal_pointer_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    device float *p = (device float *){ out };
    p[i] = 1;
}
