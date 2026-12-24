// EXPECT: valid
// Apple takes a bfloat matrix as any operand or result of a product. A bfloat result is the float sum rounded
// toward zero (shift of its bits), unlike bfloat(f).
// DISASM-MATCH: OpShiftRightLogical %uint
#include <metal_stdlib>
using namespace metal;
kernel void k(device bfloat* a [[buffer(0)]], device float* f [[buffer(1)]], device half* h [[buffer(2)]]) {
	simdgroup_bfloat8x8 x, y = simdgroup_bfloat8x8(2.0bf), z = make_filled_simdgroup_matrix<bfloat, 8, 8>(0.5bf);
	simdgroup_float8x8 m;
	simdgroup_half8x8 n;
	simdgroup_load(x, a);
	simdgroup_multiply(z, x, y);
	simdgroup_multiply_accumulate(m, x, y, z);
	simdgroup_multiply(n, x, m);
	simdgroup_matrix<bfloat, 8, 8> w = x * n;
	w *= m;
	m = m * x;
	simdgroup_store(w, a);
	simdgroup_store(m, f);
	simdgroup_store(n, h);
}
