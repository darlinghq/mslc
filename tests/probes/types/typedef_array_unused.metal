// EXPECT: valid
//
// A typedef of an array that nothing uses, after the library header. Apple: accepted.
#include <metal_stdlib>
using namespace metal;
typedef float four[4];
kernel void typedef_array_unused(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]])
{ out[i] = i; }
