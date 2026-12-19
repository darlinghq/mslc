// Structs defined in blocks: their layout through a buffer pointer (with alignas), their values as locals, copies,
// array elements and temporaries, their member functions and constructors, and a name reused by two blocks and two
// functions. The values that come back are compared with Apple's. Every leaf is a uint or an int.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=17 cases=2 elems=64

struct L { uint x; uint y; uint z; };

static uint twice(uint x) { return x * 2u; }
static uint first(uint x) { struct T { uint a; uint b; }; T t = { x, 2u }; return t.a + t.b; }
static uint second(uint x) { struct T { uint3 v; uint a; }; T t = { uint3(x), 5u }; return t.v.y + t.a + uint(sizeof(T)); }

kernel void local_struct(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
	device uint *raw [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	const uint a = in[i];
	L file = { a, 2u, 3u };
	uint sum = first(a) + second(a) + file.z;
	{
		struct L { uint a; };
		L l = { a + 1u };
		sum += l.a + uint(sizeof(L));
	}
	{
		struct alignas(16) L { uint a; uint3 v; };
		L l = { a, uint3(a, 7u, 9u) }, m;
		m = l;
		m.v.y += 4u;
		sum += m.v.y + m.a + uint(sizeof(L)) + uint(alignof(m));
	}
	struct P { uint head; alignas(16) uint tail; uint last; };
	device P *p = (device P *)raw;
	p[i].head = a + 1u;
	p[i].tail = a + 2u;
	p[i].last = uint(sizeof(P));

	struct M {
		uint v;
		M(uint x) : v(x + 1u) {}
		uint doubled() const { return twice(v); }
		static uint three() { return 3u; }
	};
	M made(a);
	struct { uint a; int b; } anonymous = { a, -2 };
	struct E { uint a; uint b; } es[2] = { { a, 1u }, { 2u, a } };
	sum += made.doubled() + M::three() + anonymous.a + uint(anonymous.b) + es[i & 1u].b + E{ 4u, a }.b
		+ (struct E){ a, 6u }.a;
	out[i] = sum;
}
