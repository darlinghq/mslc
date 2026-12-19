// EXPECT: error redefinition of "L"
//
// Apple: "redefinition of 'L'".
kernel void local_struct_redefinition_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct L { float a; };
    struct L { float a; };
    out[i] = 1;
}
