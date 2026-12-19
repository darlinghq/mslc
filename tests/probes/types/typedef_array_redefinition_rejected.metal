// EXPECT: error typedef redefinition with different types ('float[3]' vs 'float[2]')
//
// Apple: "typedef redefinition with different types ('float[3]' vs 'float[2]')".
typedef float V[2];
typedef float V[3];
kernel void typedef_array_redefinition_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
