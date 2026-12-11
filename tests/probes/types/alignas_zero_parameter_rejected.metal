// EXPECT: error alignas is not valid between the qualifiers and the type, or on a parameter
//
// alignas(0) has no effect, but it is still not allowed on a function parameter.
void f(alignas(0) int p) {}
kernel void alignas_zero_parameter_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
