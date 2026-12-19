// EXPECT: error zero-length arrays are not permitted
//
// Apple: "zero-length arrays are not permitted in C++", for the typedef and the alias alike.
using V = float[0];
kernel void typedef_array_zero_length_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
