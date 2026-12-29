// EXPECT: valid
// Thread pointer to array<T, N>: local pointer, helper parameter, transitive call, element write,
// size/front/back, and dereference.
#include <metal_stdlib>
using namespace metal;
static float2 leafRead(const thread array<float2, 3>* p, uint i) {
    return (*p)[i] + p->front() + p->back() + float2(float(p->size()), float((*p).size()));
}
static float2 bounce(thread array<float2, 3>* p, uint i) {
    (*p)[0] = float2(2.0f, 3.0f);
    return leafRead(p, i) + p[0][1];
}
kernel void k(device float2* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    thread array<float2, 3> a = array<float2, 3>{float2(1.0f), float2(4.0f, 5.0f), float2(6.0f, 7.0f)};
    thread array<float2, 3>* p = &a;
    out[i] = bounce(p, i % 3u);
}
