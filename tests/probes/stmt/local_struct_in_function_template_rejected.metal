// EXPECT: error a struct defined in the body of a function template is not lowered
//
// mslc is stricter than Apple, which accepts it: an instance of a function template declares no struct.
template <typename T> static T pass(T x) { struct L { T a; }; L l = { x }; return l.a; }
kernel void local_struct_in_function_template_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = pass(1.0f);
}
