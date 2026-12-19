// EXPECT: valid
// DISASM-MATCH: OpTypeArray %_arr_float_uint_4 %uint_2
// A local array of an array alias is a two-dimensional array. Apple: accepted (#251)
#include <metal_stdlib>
using namespace metal;
using A = float[4];
kernel void using_alias_of_array_of_alias(device float *o [[buffer(0)]]) {
  A x[2];
  x[1][1] = 1.0;
  o[0] = x[1][1];
}
