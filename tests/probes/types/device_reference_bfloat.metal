// Device references to scalar bfloat, bfloat vectors and packed_bfloat vectors as helper parameters.
// EXPECT: valid
#include <metal_stdlib>
using namespace metal;

struct S { bfloat b; bfloat3 v3; packed_bfloat3 p3; };

static void forward_add(device bfloat& x, float d) { x = bfloat(float(x) + d); }
static void add_scalar(device bfloat& x, float d) { forward_add(x, d); }
static float read_const(const device bfloat& x) { return float(x); }
static void bump_vec_inner(device bfloat3& v, uint lane) {
    v = bfloat3(bfloat(float(v.x) + 1.0f), bfloat(float(v.y) + 2.0f), bfloat(float(v.z) + 3.0f));
    v.xy = bfloat2(v.y, v.x);
    v[lane] = bfloat(4.0f);
}
static void bump_vec(device bfloat3& v, uint lane) { bump_vec_inner(v, lane); }
static float sum_packed(const device packed_bfloat3& p) { return float(p.x) + float(p[1]) + float(p.z); }
static void write_packed_inner(device packed_bfloat3& p) { p.xz = bfloat2(bfloat(1.0f), bfloat(2.0f)); }
static void write_packed(device packed_bfloat3& p) { write_packed_inner(p); }

kernel void k(device S* s [[buffer(0)]], device bfloat* b [[buffer(1)]],
    device float* out [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    add_scalar(s[i].b, 1.0f);
    add_scalar(b[i], 2.0f);
    bump_vec(s[i].v3, i % 3u);
    write_packed(s[i].p3);
    out[i] = read_const(s[i].b) + read_const(b[i]) + float(s[i].v3.x) + sum_packed(s[i].p3);
}
