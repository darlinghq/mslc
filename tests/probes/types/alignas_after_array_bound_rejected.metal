// EXPECT: error expected ; after a declaration, found identifier "alignas"
//
// alignas after the array bound is not accepted.

kernel void alignas_after_array_bound_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    int x[2] alignas(16) = {1, 2};
    out[i] = float(x[0]);
}
