// EXPECT: error an array type needs its length here
//
// mslc is stricter than Apple, which takes the length of "(float[]){...}" from the list.
kernel void compound_literal_unsized_array_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = (float[]){ 1.0, 2.0 }[1];
}
