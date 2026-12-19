// EXPECT: error brackets are not allowed here
//
// "float[2] p" is not a parameter of an array alias. Apple refuses it ("expected ')'").
static float second(float[2] p) { return p[1]; }
kernel void array_brackets_before_parameter_name_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float v[2] = { 1.0, 2.0 };
    out[i] = second(v);
}
