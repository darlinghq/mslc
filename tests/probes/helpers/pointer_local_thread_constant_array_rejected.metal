// EXPECT: error points into constant memory
// A file-scope constant array cannot initialize a thread pointer local, as in Apple.
constant float table[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
kernel void pointer_local_thread_constant_array_rejected(device float* out [[buffer(0)]])
{
    const thread float* p = table;
    out[0] = p[1];
}
