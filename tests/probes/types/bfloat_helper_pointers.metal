// EXPECT: valid
// Device, constant and threadgroup pointer parameters of helpers, and pointer locals, to bfloat and bfloatN:
// what they address is the 16-bit words, converted on each load and store.
// DISASM-MATCH: OpTypePointer PhysicalStorageBuffer %ushort
#include <metal_stdlib>
using namespace metal;
static void add(device bfloat* p) { p[0] += 1.0bf; p[1] = p[1] * p[1]; }
static float read(const device bfloat* p, uint i) { return p[i]; }
static float first(constant bfloat* p) { return p[1]; }
static void vec(device bfloat3* p) { p[1] = p[0] + p[1]; }
static void shared(threadgroup bfloat4* p) { p[0] += p[1]; p[1].y = 2.0bf; }
kernel void k(device bfloat* x [[buffer(0)]], device float* o [[buffer(1)]], constant bfloat* c [[buffer(2)]],
		device bfloat3* w [[buffer(3)]], device bfloat4* v [[buffer(4)]]) {
	threadgroup bfloat4 l[2];
	l[0] = v[0];
	l[1] = v[1];
	shared(l);
	v[2] = l[0];
	add(x + 8);
	vec(w);
	device bfloat* q = x + 16;
	device bfloat* s = q + 2;
	*s = *q + *q;
	q += 4;
	q[1] = q[0] * s[0];
	q++;
	const device bfloat4* vp = v + 1;
	o[0] = read(x, 5) + first(c) + *q + vp->y + (*vp).z;
}
