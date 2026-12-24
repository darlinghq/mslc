// EXPECT: valid
//
// A kernel's buffer pointer parameter is a variable too.
kernel void pointer_parameter_reassigned_in_kernel(device float *out [[buffer(0)]],
    const device float *p [[buffer(1)]])
{
    p += 2;
    *out++ = *p;
    *out = 1.0f;
}
