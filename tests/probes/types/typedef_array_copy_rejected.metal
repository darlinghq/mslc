// EXPECT: error array initializer must be an initializer list
//
// An array typedef is still an array: it is not copied. Apple: "array initializer must be an initializer list".
typedef float V[2];
kernel void typedef_array_copy_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    V v = { 1.0, 2.0 };
    V w = v;
    out[i] = w[1];
}
