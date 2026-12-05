// EXPECT: error cannot store through a pointer expression
//
// Apple: "read-only variable is not assignable".
struct S { uint a; uint b; };
kernel void pointer_cast_const_stepped_store_rejected(device char* r [[buffer(0)]], constant char* c [[buffer(1)]])
{
    *((device const uint*)r + 1) = 1;
}
