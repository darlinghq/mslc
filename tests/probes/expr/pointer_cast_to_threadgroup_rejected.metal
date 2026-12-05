// EXPECT: error a cast to a pointer is lowered in the device and constant address spaces only
//
// Apple accepts this cast; mslc lowers device and constant pointers only (known-issues.md).
kernel void pointer_cast_to_threadgroup_rejected(device uint* out [[buffer(0)]], threadgroup uint* t [[threadgroup(0)]])
{
    threadgroup float* p = (threadgroup float*)t;
    out[0] = uint(p[0]);
}
