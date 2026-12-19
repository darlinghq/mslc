// EXPECT: valid
// DISASM: %ulong_32 = OpConstant %ulong 32
// An array of an array alias in sizeof is a two-dimensional array. Apple: accepted, 32 (#251)
#include <metal_stdlib>
using namespace metal;
using A = float[4];
kernel void using_alias_of_array_array(device float *o [[buffer(0)]]) {
  o[0] = sizeof(A[2]);
}
