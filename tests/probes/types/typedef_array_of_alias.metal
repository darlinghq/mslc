// EXPECT: valid
// DISASM-MATCH: OpTypeArray %_arr_float_uint_2 %uint_3
//
// An array of an array typedef: the typedef's lengths are the innermost. Apple: "V v[3]" is float[3][2], 24 bytes.
typedef float V[2];
typedef V W[3];
typedef float M[2][3];
using U = float[2][3];
static_assert(sizeof(W) == 24, "typedef of a typedef");
static_assert(sizeof(V[3]) == 24, "written in sizeof");
static_assert(sizeof(M) == 24 && sizeof(U) == 24, "two lengths");
constant V rows[2] = { { 1, 2 }, { 3, 4 } };
kernel void typedef_array_of_alias(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    V v[3] = { { 1, 2 }, { 3, 4 }, { 5, 6 } };
    W w = { { 1, 2 }, { 3, 4 }, { 5, 6 } };
    V deduced[] = { { 1, 2 }, { 3, 4 } };
    M m = { { 1, 2, 3 }, { 4, 5, 6 } };
    static_assert(sizeof(v) == 24, "local");
    static_assert(sizeof(deduced) == 16, "outer length from the list");
    out[i] = v[2][1] + w[1][0] + deduced[1][1] + m[1][2] + rows[1][i & 1];
}
