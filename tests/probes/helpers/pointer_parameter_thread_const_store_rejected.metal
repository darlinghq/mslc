// EXPECT: error cannot assign through a pointer to const
//
// Moving a thread pointer to const does not let it be written through, as in Apple.
float f(const thread float *p) { p++; p[0] = 1.0f; return *p; }
kernel void pointer_parameter_thread_const_store_rejected(device float *out [[buffer(0)]])
{
    float a[3] = { 4, 5, 6 };
    out[0] = f(a);
}
