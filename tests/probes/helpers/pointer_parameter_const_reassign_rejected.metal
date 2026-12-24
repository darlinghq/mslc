// EXPECT: error cannot assign to the pointer "p", which is const
//
// A pointer parameter declared const cannot be moved, as in Apple.
kernel void pointer_parameter_const_reassign_rejected(device float *out [[buffer(0)]],
    const device float *const p [[buffer(1)]])
{
    p += 2;
    out[0] = *p;
}
