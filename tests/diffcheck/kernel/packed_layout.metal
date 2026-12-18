// __attribute__((packed)) on structs and fields, read and written through buffers at offsets no SPIR-V member of
// the type can have, so the offsets, strides and byte order mslc gives them are compared with Apple's by the values
// that come back. Every leaf that is written is an integer, or a float set from a small integer: a NaN would pass a
// tolerance check. N holds an unpacked struct at offset 1, U an anonymous union, F one packed field, O and A packed
// structs inside unpacked ones and with an alignment of their own.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=7 cases=3 elems=16
// DIFFCHECK-BYTE-LAYOUT: inP mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outP mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inQ mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outQ mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inF mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outF mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inO mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outO mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inA mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outA mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inN mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outN mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inU mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outU mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: inM mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: outM mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared
// DIFFCHECK-BYTE-LAYOUT: cu mslc stores a member packed leaves unaligned as bytes; the stride and the values are still compared

struct __attribute__((packed)) P { uchar c; uint a; int3 v; ushort s; ulong l; short2 h; char3 k; uint arr[3]; };
struct Q { uint a; uchar c; } __attribute__((packed));
struct F { uchar c; uint a __attribute__((packed)); uchar d; int e; };
struct O { uchar c; Q q; uint f; Q qs[2]; };
struct __attribute__((packed, aligned(8))) A { uchar c; uint a; };
struct J { ushort s; uint3 v; };
struct I { uchar c; uint a; J j; uint arr[2]; };
struct __attribute__((packed)) N { uchar c; I i; uchar d; I is[2]; };
struct __attribute__((packed)) U { uchar c; union { uint u; int s; }; uchar d; };
struct __attribute__((packed)) M { uchar c; bool b; half h; packed_int3 pf; float f; bool3 b3; short3 h3; long l; };
template <typename T> struct __attribute__((packed)) TP { uchar c; T a; };

static uint sum(P p) { return p.a + uint(p.v.y) + p.arr[1]; }
static uint take(I i) { return i.a + i.j.v.z + i.arr[1]; }
static void bump(device N *n) { n->i.a += 1u; n[0].is[1].j.s += ushort(2); }

kernel void packed_layout(
	device const P *inP [[buffer(0)]], device P *outP [[buffer(1)]],
	device const Q *inQ [[buffer(2)]], device Q *outQ [[buffer(3)]],
	device const F *inF [[buffer(4)]], device F *outF [[buffer(5)]],
	device const O *inO [[buffer(6)]], device O *outO [[buffer(7)]],
	device const A *inA [[buffer(8)]], device A *outA [[buffer(9)]],
	device const N *inN [[buffer(10)]], device N *outN [[buffer(11)]],
	device const U *inU [[buffer(12)]], device U *outU [[buffer(13)]],
	device const M *inM [[buffer(14)]], device M *outM [[buffer(15)]],
	constant TP<uint3> &cu [[buffer(16)]], device uint *sizes [[buffer(17)]],
	uint i [[thread_position_in_grid]])
{
	outP[i].c = inP[i].c + uchar(1);
	outP[i].a = inP[i].a + 2u;
	outP[i].v = inP[i].v + 3;
	outP[i].v.y += 5;
	outP[i].v[2] = inP[i].v[0];
	outP[i].s = inP[i].s;
	outP[i].s += ushort(4);
	outP[i].l = inP[i].l + 5ul;
	outP[i].h = inP[i].h.yx;
	outP[i].k = inP[i].k;
	outP[i].arr[0] = inP[i].arr[2];
	outP[i].arr[1] = inP[i].arr[0];
	outP[i].arr[2] = 0u;
	outP[i].arr[i % 3u] += inP[i].arr[1] + 6u;
	outQ[i] = inQ[i];
	outQ[i].a += 7u;
	F f = inF[i];
	f.a += 8u;
	f.e -= 1;
	outF[i] = f;
	outO[i].c = inO[i].c;
	outO[i].q = inO[i].q;
	outO[i].f = inO[i].f + inO[i].q.a;
	outO[i].qs[1] = inO[i].qs[0];
	outO[i].qs[0].a = inO[i].qs[1].a + 9u;
	outO[i].qs[0].c = inO[i].qs[1].c;
	outA[i].c = inA[i].c;
	outA[i].a = inA[i].a + 10u;
	outN[i].c = inN[i].c;
	outN[i].i = inN[i].i;
	outN[i].i.j.v.y += 3u;
	outN[i].d = inN[i].d;
	outN[i].is[0] = inN[i].is[1];
	outN[i].is[1] = inN[i].is[0];
	outN[i].is[1].a += 4u;
	outN[i].is[1].arr[i & 1u] = inN[i].i.arr[1];
	bump(outN + i);
	outU[i].c = inU[i].c;
	outU[i].u = inU[i].u + 5u;
	outU[i].d = inU[i].d;
	M m = inM[i];
	m.h = half(float(m.pf.x & 255));
	m.pf.y += 6;
	m.f = float(m.l & 1023);
	m.b3.x = m.b;
	m.h3 = m.h3.zyx;
	m.l -= 7;
	outM[i] = m;
	outM[i].b = !inM[i].b3.y;
	outM[i].pf.z = inM[i].pf.x;
	outM[i].h3.x = short(inM[i].c);
	P p = inP[i];
	I local = inN[i].is[1];
	threadgroup P tg[16];
	tg[i] = p;
	tg[i].a += 1u;
	sizes[i] = sum(p) + tg[i].a + take(local) + cu.a.y + as_type<uint>(inM[i].f) + uint(sizeof(P))
		+ (uint(alignof(P)) << 8) + (uint(sizeof(N)) << 16) + (uint(alignof(p.a)) << 24);
}
