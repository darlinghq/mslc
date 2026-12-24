// EXPECT: error are not pointers to compatible types
kernel void pointer_difference_of_two_types_rejected(device float *out [[buffer(0)]],
    const device int *a [[buffer(1)]], const device float *b [[buffer(2)]])
{
    out[0] = a - b;
}
