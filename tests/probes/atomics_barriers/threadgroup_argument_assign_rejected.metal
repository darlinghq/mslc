// EXPECT: error point into different arrays
//
// Apple accepts reassigning the pointer. The argument names threadgroup memory of a length the host sets, and
// a pointer into one array cannot be given another, so the
// diagnostic must not print the placeholder length mslc keeps for it.
kernel void threadgroup_argument_assign_rejected(threadgroup float* a [[threadgroup(0)]], threadgroup float* b [[threadgroup(1)]])
{ a = b; }
