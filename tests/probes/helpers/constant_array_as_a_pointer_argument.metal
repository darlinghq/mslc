// EXPECT: valid
//
// A file-scope constant array is given to a constant pointer parameter whole, at an offset or through a
// pointer local, and the helper moves and subtracts it as any pointer. A buffer goes to the same helper.
// Apple (macOS 27.3, Apple M2) accepts each.
#include <metal_stdlib>
using namespace metal;
struct S { int a; float b; float3 v; };
constant float table[4] = { 1, 2, 3, 4 };
constant S structs[2] = { { 1, 2, float3(1) }, { 3, 4, float3(2) } };
float at(constant float *p, int n) { return p[n] + *p + *(p + 1); }
float next(constant float *p) { p += 1; return at(p, 1) + (p - table); }
float member(constant S *p) { return p[1].b + p->a + (p + 1)->v.y; }
kernel void constant_array_as_a_pointer_argument(device float *out [[buffer(0)]],
    constant float *c [[buffer(1)]])
{
    constant float *p = table + 1;
    out[0] = at(table, 1) + at(table + 1, 1) + at(&table[1], 1) + at(c, 1) + at(p, 1);
    out[1] = next(table) + member(structs) + p[1] + (p - table);
}
