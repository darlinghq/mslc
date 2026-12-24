// EXPECT: error which is not a buffer
//
// A constant array is in the constant address space, which a device pointer does not take (Apple refuses it).
constant float table[4] = { 1, 2, 3, 4 };
float f(device float *p) { return *p; }
kernel void constant_array_as_a_device_pointer_rejected(device float *out [[buffer(0)]])
{
    out[0] = f(table);
}
