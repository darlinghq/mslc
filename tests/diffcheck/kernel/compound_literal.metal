// Compound literals, "(T){...}", of a struct, a scalar, a vector, an enum and an array, as an initialiser, an
// argument, a return value, an assignment source, a conditional operand, an indexed array and a member access. The
// values that come back are compared with Apple's. Every leaf is a uint or an int.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=5 cases=2 elems=16

struct Inner { uint x; uint y; };
struct F { uint a; int b; Inner in; uint3 v; uint tail[2]; };
enum E { First = 3, Second = 9 };
typedef uint Pair[2];
constant Inner origin = (Inner){ 21u, 22u };

static uint sum(F f) { return f.a + uint(f.b) + f.in.x + f.in.y + f.v.x + f.v.y + f.v.z + f.tail[0] + f.tail[1]; }
static F make(uint a) { return (F){ a, 2, { a + 1u }, (uint3){ a, 3u, 4u } }; }

kernel void compound_literal(device const F *in [[buffer(0)]], device F *out [[buffer(1)]],
	device uint *scalars [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	const uint a = in[i].a;
	F f = (struct F){ a, in[i].b, { in[i].in.y, in[i].in.x }, in[i].v.zyx, { in[i].tail[1], in[i].tail[0] } };
	out[i] = (i & 1u) != 0u ? (F){ .a = sum(f), .in = { 1u, 2u } } : (const F){ f.tail[0], f.b, f.in, f.v, { 3u } };
	if ((i & 3u) == 2u) {
		out[i] = make(a);
	}
	if ((i & 7u) == 7u) {
		out[i].in = origin;
	}
	uint s = sum((F){ a, 1, { 2u, 3u }, uint3(4u), { 5u, 6u } });
	s += (uint){ a } * 3u + (uint3){ a, 5u, 7u }.y + (uint3){ a }.z + uint((enum E){ Second });
	s += (uint[4]){ 11u, 13u, 17u, a }[i & 3u] + (Pair){ 19u, a }[i & 1u] + (uint[2][2]){ { 1u, 2u }, { 3u, a } }[i & 1u][1];
	s += (Inner){ a, 23u }.y + (F){}.a + uint((int){ -3 });
	scalars[i] = s;
}
