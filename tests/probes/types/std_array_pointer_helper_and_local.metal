// EXPECT: valid
// Device and constant pointers to array<T, N> passed to helpers and held in local pointer variables.
// DISASM: OpTypeRuntimeArray %float
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
static float sumHelper(const device array<float, 4>* p, uint j) {
    const device array<float, 4>* q = p + 1;
    return (*p)[0] + p[j][2] + (*q)[1];
}
static float readPair(const device array<Pair, 1>* ps, uint i) {
    return (*ps)[i].a + (*ps)[i].b;
}
kernel void k(
    const device array<float, 4>* inBuf [[buffer(0)]],
    const device array<Pair, 1>* pairs [[buffer(1)]],
    device array<float, 2>* out [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    device array<float, 2>* dst = out;
    dst[i][0] = sumHelper(inBuf, i);
    (*dst)[i * 2u + 1u] = readPair(pairs, i);
}
