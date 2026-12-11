// EXPECT: error on a struct write it after "struct"
//
// alignas before the struct keyword is not accepted.
alignas(16) struct S { float a; };
kernel void alignas_before_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
