// EXPECT: valid
// DISASM-MATCH: OpTypePointer Function %float
//
// A parameter of an array typedef decays to a pointer to the first element, as "float p[2]" does, so a store through
// it is the caller's. Apple: accepted.
typedef float V[2];
static void set(V v) { v[1] = 7; }
static float first(V v[2]) { return v[1][0]; }
static float last(V v[]) { return v[1][1]; }
kernel void typedef_array_helper_parameter(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    V v = { 1.0, 2.0 };
    V rows[2] = { { 1, 2 }, { 3, 4 } };
    set(v);
    out[i] = v[1] + first(rows) + last(rows);
}
