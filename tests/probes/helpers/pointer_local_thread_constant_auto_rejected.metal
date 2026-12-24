// EXPECT: error points into constant memory
// A pointer into a file-scope constant array cannot feed a thread pointer local, as in Apple.
constant float table[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
kernel void pointer_local_thread_constant_auto_rejected(device float* out [[buffer(0)]])
{
    auto p = &table[1];
    const thread float* q = p;
    out[0] = *q;
}
