// EXPECT: error converts between mismatching address spaces
//
// Apple: "C-style cast from 'const constant uint *' to 'device float *' converts between
// mismatching address spaces".
kernel void pointer_cast_between_spaces_rejected(device float* out [[buffer(0)]], constant uint* in [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    device float* p = (device float*)in;
    out[i] = p[i];
}
