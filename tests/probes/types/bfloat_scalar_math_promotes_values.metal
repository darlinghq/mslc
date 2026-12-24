// EXPECT: valid
// The arguments are widened by a shift of the 16 bits, and the float instruction answers.
// DISASM-MATCH: OpShiftLeftLogical %uint
// DISASM-MATCH: OpExtInst %float %[0-9A-Za-z_]+ Sqrt
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]]) { o[0] = sqrt(a[0]); }
