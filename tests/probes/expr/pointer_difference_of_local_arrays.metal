// EXPECT: valid
//
// Into one thread, threadgroup or file-scope constant array, with or without a pointer local between.
constant float table[4] = { 1, 2, 3, 4 };
kernel void pointer_difference_of_local_arrays(device float *out [[buffer(0)]])
{
    float a[4] = { 0, 0, 0, 0 };
    thread float *q = a + 3;
    out[0] = q - a;
    out[1] = &a[2] - &a[0];
    constant float *c = table + 2;
    out[2] = c - table;
    out[3] = &table[3] - &table[1];
}
