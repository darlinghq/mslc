// EXPECT: valid
//
// The same for thread and threadgroup pointer parameters, which move within the array they were given.
#include <metal_stdlib>
using namespace metal;
float digits(thread float *p) { float s = 0.0f; for (int j = 0; j < 3; ++j) s = s * 10.0f + *p++; return s; }
float last(const thread float *p) { p += 2; return *p; }
float shared_step(threadgroup float *p) { p++; *p = 9.0f; p += 1; return p[0]; }
kernel void pointer_parameter_reassigned_thread(device float *out [[buffer(0)]])
{
    float a[4] = { 1, 2, 3, 4 };
    threadgroup float t[4];
    t[2] = 3.0f;
    out[0] = digits(a) + digits(a + 1) + last(a) + shared_step(t);
}
