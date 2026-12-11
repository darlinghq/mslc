// EXPECT: error is less than its natural alignment, 8
//
// A reference is held to a pointer's alignment of 8 (Apple: less than minimum alignment of 8 for type 'int &').

kernel void alignas_reference_under_aligned_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    int x = 1;
    alignas(4) thread int &r = x;
    out[i] = float(r);
}
