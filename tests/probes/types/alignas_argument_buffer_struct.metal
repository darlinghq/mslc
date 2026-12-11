// EXPECT: valid
// REFLECT: "encoded_length": 16, "alignment": 8
//
// alignas(16) on an argument-buffer struct does not change the encoded layout Apple reports:
// alignment 8, members packed at 8 bytes each (checked against MTLArgumentEncoder).
struct alignas(16) Args { device float *p [[id(0)]]; device float *q [[id(1)]]; };
static_assert(alignof(Args) == 16, "align");

kernel void alignas_argument_buffer_struct(device float *out [[buffer(0)]], constant Args &a [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = a.p[i] + a.q[i];
}
