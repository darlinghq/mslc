// EXPECT: error brace initialization of S with declared constructors
//
// A diagnostic names a block's struct as the source does, not by the key it is kept under. Apple accepts this
// (brace initialisation through a constructor), which mslc does not lower for any struct.
kernel void local_struct_diagnostic_names_source(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct S { float a; S(float x) : a(x) {} };
    S s = { 1.0 };
    out[i] = s.a;
}
