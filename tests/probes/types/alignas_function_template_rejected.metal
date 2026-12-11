// EXPECT: error alignas does not apply to a function template
//
// alignas does not apply to a function template.
template <typename T> alignas(16) T f(T v) { return v; }
kernel void alignas_function_template_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0;
}
