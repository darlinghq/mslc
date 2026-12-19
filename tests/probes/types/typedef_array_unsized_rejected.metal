// EXPECT: error of an array without a length is not supported
//
// mslc is stricter than Apple, which takes the length of each "V v = {...}" from its list.
typedef float V[];
kernel void typedef_array_unsized_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    V v = { 1.0, 2.0 };
    out[i] = v[1];
}
