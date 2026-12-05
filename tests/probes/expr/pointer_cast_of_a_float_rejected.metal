// EXPECT: error neither a pointer into a buffer nor a scalar integer
//
// Apple: "cannot cast from type 'float' to pointer type 'device uint *'".
kernel void pointer_cast_of_a_float_rejected(device uint* out [[buffer(0)]], constant float& f [[buffer(1)]])
{
    device uint* p = (device uint*)f;
    out[0] = p[0];
}
