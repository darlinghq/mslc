// EXPECT: error brackets are not allowed here
//
// The length goes after the name of a file-scope constant too, so "float[2] g[3]" is not read as an array of an
// array alias. Apple: "brackets are not allowed here; to declare an array, place the brackets after the name".
constant float[2] g[3] = { { 1, 2 }, { 3, 4 }, { 5, 6 } };
kernel void array_brackets_before_global_name_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = g[2][1];
}
