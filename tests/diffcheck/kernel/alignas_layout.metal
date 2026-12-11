// alignas on struct, field, array field, empty subobject, anonymous union and class template, read and
// written through buffers, so the strides and offsets mslc gives them are compared with Apple's by the
// values that come back. Every leaf is a uint or an int: a float would let a NaN pass a tolerance check.
// alignof of aligned locals is written out as well.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=7 cases=2 elems=16
// DIFFCHECK-BYTE-LAYOUT: inUA mslc stores the anonymous union slot as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: outUA mslc stores the anonymous union slot as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: inUB mslc stores the anonymous union slot as bytes; the stride and the written values are still compared
// DIFFCHECK-BYTE-LAYOUT: outUB mslc stores the anonymous union slot as bytes; the stride and the written values are still compared

struct alignas(16) SA { uint a; };
struct SF { uint a; alignas(16) uint b; uint c; };
struct SR { uint h; alignas(16) uint arr[2]; uint t; };
struct alignas(16) EA {};
struct SE { uint a; EA e; uint b; };
struct UA { uint c; union alignas(16) { uint u; int i; }; };
struct UB { uint c; union { struct alignas(16) { uint a; uint b; }; int i; }; };
template <typename T> struct alignas(16) Box { T v; };
struct SB { uint c; Box<uint> b; };

kernel void alignas_layout(
	device const SA *inA [[buffer(0)]], device SA *outA [[buffer(1)]],
	device const SF *inF [[buffer(2)]], device SF *outF [[buffer(3)]],
	device const SR *inR [[buffer(4)]], device SR *outR [[buffer(5)]],
	device const SE *inE [[buffer(6)]], device SE *outE [[buffer(7)]],
	device const UA *inUA [[buffer(8)]], device UA *outUA [[buffer(9)]],
	device const UB *inUB [[buffer(10)]], device UB *outUB [[buffer(11)]],
	device const SB *inB [[buffer(12)]], device SB *outB [[buffer(13)]],
	device uint *align [[buffer(14)]],
	uint i [[thread_position_in_grid]])
{
	outA[i].a = inA[i].a + 1u;
	outF[i].a = inF[i].a + 2u;
	outF[i].b = inF[i].b + 3u;
	outF[i].c = inF[i].c + 4u;
	outR[i].h = inR[i].h + 5u;
	outR[i].arr[0] = inR[i].arr[1];
	outR[i].arr[1] = inR[i].arr[0] + 6u;
	outR[i].t = inR[i].t + 7u;
	outE[i].a = inE[i].a + 8u;
	outE[i].b = inE[i].b + 9u;
	outUA[i].c = inUA[i].c + 10u;
	outUA[i].u = inUA[i].u + 11u;
	outUB[i].c = inUB[i].c + 12u;
	outUB[i].a = inUB[i].a + 13u;
	outUB[i].b = inUB[i].b + 14u;
	outB[i].c = inB[i].c + 15u;
	outB[i].b.v = inB[i].b.v + 16u;
	alignas(32) uint v32 = i;
	alignas(8) uint v8 = i;
	uint v4 = i;
	align[i] = uint(alignof(v32)) + (uint(alignof(v8)) << 8) + (uint(alignof(v4)) << 16) + (i << 24);
}
