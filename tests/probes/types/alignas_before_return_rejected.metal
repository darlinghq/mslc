// EXPECT: error does not start one
//
// alignas is not a declaration specifier on a statement.

kernel void alignas_before_return_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    alignas(16) return;
}
