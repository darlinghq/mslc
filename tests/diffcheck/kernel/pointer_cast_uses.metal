// Pointer casts used as a pointer expression everywhere a pointer local is: -> and [] on the cast, a helper
// argument, auto, a stepped and reassigned local, a conditional, and a store through the cast.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=32 local=8 seed=1 cases=3 elems=4096
struct S { uint a; uint b; };
inline uint sumS(device const S* s, uint n) { return s[0].a + s[n].b; }
inline void put(device uint* p, uint v) { p[0] = v; }
kernel void pointer_cast_uses(device const char* raw [[buffer(0)]], device char* dst [[buffer(1)]], constant char* c [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    uint sum = ((device const S*)(raw + 8))->b;
    sum += ((device const S*)(raw + 8 * i))[1].a;
    sum += sumS((device const S*)(raw + 64), i);
    auto q = (device const uint*)(raw + 4 * i);
    sum += *q++;
    sum += *q;
    device const uint* r = (device const uint*)raw;
    r = (device const uint*)(raw + 12);
    sum += r[2];
    sum += ((constant uint*)c)[i];
    sum += i % 2 ? *(device const uint*)(raw + 20) : *(device const uint*)(raw + 24);
    *(device uint*)(dst + 4 * i) = sum;
    put((device uint*)(dst + 512 + 4 * i), sum + 1);
    ((device S*)(dst + 2048))[i].a = sum + 3;
}
