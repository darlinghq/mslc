// EXPECT: error alignas is not valid between the qualifiers and the type, or on a parameter
//
// alignas between the type and the name is not accepted.

kernel void alignas_between_type_and_name_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    int alignas(16) x = 1;
    out[i] = float(x);
}
