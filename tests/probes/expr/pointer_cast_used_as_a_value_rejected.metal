// EXPECT: error constructing a
//
// A pointer cast is a pointer expression: it is indexed, stepped and bound to a pointer local.
// As a value of another type it has no lowering (Apple accepts the cast to ulong).
kernel void pointer_cast_used_as_a_value_rejected(device uint* out [[buffer(0)]], device const float* in [[buffer(1)]])
{
    ulong a = (ulong)((device const uint*)in);
    out[0] = uint(a);
}
