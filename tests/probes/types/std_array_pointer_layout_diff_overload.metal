// EXPECT: valid
// Layout (sizeof == 8, member offset == 8), pointer difference (stride N * sizeof(T)), mixed signed/unsigned
// indices in p[j][i], overload resolution, resource struct entry param, and argument buffer member.
// DISASM: 1 Offset 8
// DISASM: %ulong_16 = OpConstant %ulong 16
// DISASM: OpSDiv %long
// DISASM: OpSConvert %long
#include <metal_stdlib>
using namespace metal;
struct WithPtr {
    const device array<float, 4>* p;
    uint tag;
};
struct Res {
    const device array<uint, 4>* raw [[buffer(0)]];
};
struct ArgBuf {
    const device array<uint, 2>* arr [[id(0)]];
    uint tag [[id(1)]];
};
struct Pair { float a; float b; };
static float pick(const device array<float, 4>* p, uint i) { return (*p)[i]; }
static float pick(const device array<float, 4>* p, int i) { return (*p)[i]; }
static float pick(const device array<float, 2>* p, uint i) { return (*p)[i]; }
static float pick(const device float* p, uint i) { return p[i]; }
static float pickThread(const thread array<float2, 3>* p, uint i) { return (*p)[i].x; }
static float pickThread(const thread array<float2, 3>* p, int i) { return (*p)[i].y; }
static float mixedIdx(const device array<Pair, 4>* p, int j, uint i) {
    return p[j][i].a + p[i][j].b;
}
kernel void k(
    Res res,
    constant ArgBuf& ab [[buffer(1)]],
    const device array<float, 4>* a4 [[buffer(2)]],
    const device array<float, 2>* a2 [[buffer(3)]],
    const device float* f1 [[buffer(4)]],
    const device array<Pair, 4>* pairs [[buffer(5)]],
    const device WithPtr* wp [[buffer(6)]],
    device float* out [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    static_assert(sizeof(a4) == 8, "pointer to array<T, N> is 8 bytes");
    static_assert(sizeof(WithPtr) == 16, "struct with pointer to array<T, N> + uint is 16 bytes");
    thread array<float2, 3> localArr = array<float2, 3>{float2(1.0f), float2(2.0f), float2(3.0f)};
    thread array<float2, 3>* lp = &localArr;
    static_assert(sizeof(lp) == 8, "thread pointer to array<T, N> is 8 bytes");
    const device array<float, 4>* q = a4 + 1;
    long diff = q - a4;
    int neg = -1;
    out[tid] = float(diff) + pick(a4, tid) + pick(a4, neg) + pick(a2, tid) + pick(f1, tid)
        + mixedIdx(pairs + 1, neg, 2u) + float((*res.raw)[tid]) + float((*ab.arr)[tid]) + float(ab.tag)
        + float(wp[0].tag) + (*wp[0].p)[0] + pickThread(&localArr, tid % 3u) + pickThread(lp, 1);
}
