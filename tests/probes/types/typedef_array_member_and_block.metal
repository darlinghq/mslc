// EXPECT: valid
//
// An array typedef as a member of a struct, in a namespace and in a block, where two blocks may reuse the name.
// Apple: accepted, sizeof(S::V) 8.
struct S { typedef float V[2]; V v; };
namespace N { typedef int I[3]; }
static_assert(sizeof(S::V) == 8, "member typedef");
kernel void typedef_array_member_and_block(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    S::V w = { 3, 4 };
    N::I n = { 1, 2, 3 };
    float sum = w[1] + n[2];
    {
        typedef float V[2];
        V v = { 1.0, 2.0 };
        sum += v[1];
    }
    {
        typedef int V[3];
        V v = { 1, 2, 3 };
        sum += v[2];
    }
    out[i] = sum;
}
