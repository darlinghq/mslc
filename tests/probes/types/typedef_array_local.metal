// EXPECT: valid
// DISASM-MATCH: OpTypeArray %float %uint_2
//
// A typedef of an array, the same type the alias "using V = float[2];" names. Apple: accepted, sizeof(V) 8.
typedef float V[2];
typedef float V[2];
using V = float[2];
typedef V Same;
static_assert(sizeof(V) == 8, "size");
static_assert(alignof(V) == 4, "align");
constant V table = { 3.0, 4.0 };
kernel void typedef_array_local(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    V v = { 1.0, 2.0 };
    const Same w = { 5.0, 6.0 };
    out[i] = v[0] + v[1] + table[1] + w[1];
}
