// Device references to scalar bfloat, bfloat vectors and packed_bfloat3 places.
// Copyright (C) 2026 Lubos Dolezel
#include <metal_stdlib>
using namespace metal;
// RUN: grid=32 local=8 seed=1 cases=3 elems=256

struct S { bfloat b; bfloat3 v; packed_bfloat3 p; float r; };

static void add_one(device bfloat& x) { x = bfloat(float(x) + 1.0f); }
static void forward_add(device bfloat& x) { add_one(x); }
static void bump_v(device bfloat3& v) {
    v = bfloat3(bfloat(float(v.x) + 1.0f), bfloat(float(v.y) + 2.0f), bfloat(float(v.z) + 3.0f));
    v.y = bfloat(float(v.y) + 4.0f);
}
static void bump_p(device packed_bfloat3& p) {
    p = bfloat3(bfloat(float(p.x) + 0.5f), bfloat(float(p.y) + 1.5f), bfloat(float(p.z) + 2.5f));
    p[1] = bfloat(float(p[1]) + 2.0f);
}
static float rd_p(const device packed_bfloat3& p) {
    return float(p.x) + 3.0f * float(p[1]) + 5.0f * float(p.z);
}

kernel void device_reference_bfloat(
    device const int* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    float base = float((in[i] & 15) + 1);
    device S* s = (device S*)out;
    s[i].b = bfloat(base);
    s[i].v = bfloat3(bfloat(base), bfloat(base + 1.0f), bfloat(base + 2.0f));
    s[i].p = bfloat3(bfloat(base + 0.5f), bfloat(base + 1.5f), bfloat(base + 2.5f));
    forward_add(s[i].b);
    bump_v(s[i].v);
    bump_p(s[i].p);
    s[i].r = float(s[i].b) + float(s[i].v.x) + 2.0f * float(s[i].v.y) + 4.0f * float(s[i].v.z) + rd_p(s[i].p);
}
