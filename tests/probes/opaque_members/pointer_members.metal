// EXPECT: valid
// A value struct holds device and constant pointers: a local, a copy, a helper's parameter and return value,
// a member assigned by itself, nested and in an array.
// DISASM: OpConvertUToPtr
#include <metal_stdlib>
using namespace metal;
struct Block { float4 first; float4 table[2]; };
struct Pointers { constant Block* block; constant float4* extra; };
struct Nest { Pointers inner; int index; };
static float4 readValue(Pointers p) { return p.block->table[1] + p.extra[1]; }
static float4 readReference(thread Nest& n) { return readValue(n.inner) + n.inner.block->first; }
static Pointers make(constant Block* block, constant float4* extra) {
	Pointers p;
	p.block = block;
	p.extra = extra;
	return p;
}
kernel void k(constant Block& block [[buffer(0)]], constant float4* extra [[buffer(1)]],
		device float4* out [[buffer(2)]]) {
	Nest n = {{&block, extra}, 0};
	Pointers list[2] = {n.inner, make(&block, extra + 1)};
	Pointers none = {};
	none = list[1];
	out[0] = readReference(n) + readValue(none) + list[1].extra[0];
}
