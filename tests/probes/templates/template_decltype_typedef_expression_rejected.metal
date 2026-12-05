// EXPECT: error lowered only for an entry-point template
// Apple accepts a decltype of an expression; mslc lowers only decltype(entry<args>) and refuses the rest.
#include <metal_stdlib>
using namespace metal;
typedef decltype(1 + 2) t;
kernel void k(device int* o [[buffer(0)]]) { o[0] = 1; }
