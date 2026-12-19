// EXPECT: error templates cannot be declared inside of a local class
//
// Apple: "templates cannot be declared inside of a local class".
kernel void local_struct_member_template_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct A { float a; template <typename T> T twice(T v) const { return v * 2; } };
    A x = { 1.0 };
    out[i] = x.twice(2.0f);
}
