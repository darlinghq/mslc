// EXPECT: error a cast to the array type float[2] is not allowed
//
// Apple: "C-style cast from 'float' to 'V' (aka 'float[2]') is not allowed"; the functional and the static_cast
// spellings are refused the same way.
typedef float V[2];
kernel void sizeof_cast_to_array_typedef_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = sizeof((V)1.0f);
}
