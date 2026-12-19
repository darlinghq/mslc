// Named unions read and written through buffers: the size, the stride an alignas gives, an anonymous struct
// alternative and a typedef'd union, compared with Apple's by the values that come back. Every leaf is a uint or an
// int: a float would let a NaN pass a tolerance check.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=13 cases=2 elems=16
// DIFFCHECK-BYTE-LAYOUT: inU mslc stores the union as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: outU mslc stores the union as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: inA mslc stores the union as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: outA mslc stores the union as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: inP mslc stores the union as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: outP mslc stores the union as bytes; the stride and the written values are still compared

union U { uint u; int i; };
union alignas(16) A { uint u; int i; };
typedef union { struct { uint x; uint y; }; uint2 v; uint first; } P;

kernel void union_named_layout(
	device const U *inU [[buffer(0)]], device U *outU [[buffer(1)]],
	device const A *inA [[buffer(2)]], device A *outA [[buffer(3)]],
	device const P *inP [[buffer(4)]], device P *outP [[buffer(5)]],
	device uint *sizes [[buffer(6)]],
	uint i [[thread_position_in_grid]])
{
	outU[i].i = inU[i].i >> 1;
	outA[i].u = uint(inA[i].i) + 3u;
	outP[i].v = inP[i].v.yx;
	outP[i].x = inP[i].first + outP[i].y;
	sizes[i] = uint(sizeof(U)) + (uint(sizeof(A)) << 8) + (uint(sizeof(P)) << 16) + (uint(alignof(A)) << 24);
}
