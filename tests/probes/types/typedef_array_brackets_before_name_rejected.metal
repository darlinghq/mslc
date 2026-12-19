// EXPECT: error brackets are not allowed here
//
// The length goes after the name. Apple: "brackets are not allowed here; to declare an array, place the brackets
// after the name".
typedef float[2] V;
kernel void typedef_array_brackets_before_name_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1;
}
