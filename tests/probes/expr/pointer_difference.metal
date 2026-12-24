// EXPECT: valid
// DISASM: OpSDiv %long
// DISASM-MATCH: OpConstant %ulong 16[^0-9]
// DISASM-MATCH: OpConstant %ulong 12[^0-9]
//
// The difference of two pointers to one type is a ptrdiff_t counting elements, so it divides the byte
// distance by the element's size: 4 for float, 16 for float3 and 12 for packed_float3. Apple (macOS 27.3,
// Apple M2) gives 3, -6, 4 and 4.
#include <metal_stdlib>
using namespace metal;
long length_of(const device float *a, const device float *b) { return b - a; }
kernel void pointer_difference(device float *out [[buffer(0)]], const device float *in [[buffer(1)]],
    const device float3 *v [[buffer(2)]], const device packed_float3 *k [[buffer(3)]])
{
    const device float *q = in + 3;
    ptrdiff_t d = q - in;
    out[0] = d;
    out[1] = (in - q) * 2;
    out[2] = length_of(in + 1, in + 5);
    out[3] = (v + 5) - (v + 1) + ((k + 5) - (k + 1));
}
