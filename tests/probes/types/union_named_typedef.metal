// EXPECT: valid
//
// A typedef that defines a union, with and without a tag, and the elaborated "union T". Apple: accepted.
typedef union { float a; int b; } U;
typedef union T { uint a; int b; } W;
static_assert(sizeof(U) == 4 && sizeof(W) == 4 && sizeof(union T) == 4, "size");
kernel void union_named_typedef(device U *u [[buffer(0)]], device union T *t [[buffer(1)]], device const W *w [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    u[i].a = 1.0;
    t[i].b = u[i].b + w[i].b;
}
