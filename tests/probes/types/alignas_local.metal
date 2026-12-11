// EXPECT: valid
// DISASM-MATCH: OpVariable %_ptr_Function_[A-Za-z_0-9]+ Function
//
// alignas leading, after the name before an array bound, and shared by every declarator.

kernel void alignas_local(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(16) float x = 1.0;
    float y alignas(16) [2] = {1.0, 2.0};
    alignas(16) float z = 2.0, w = 3.0;
    static_assert(alignof(x) == 16, "leading");
    static_assert(alignof(y) == 16, "post-name");
    static_assert(alignof(w) == 16, "shared");
    out[i] = x + y[1] + z + w;
}
