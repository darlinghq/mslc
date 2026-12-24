// EXPECT: error exp takes no bfloat vector
// Apple: no matching function for a bfloat vector (MSL 6 names half and float only).
kernel void k(device float4* o [[buffer(0)]], device bfloat4* a [[buffer(1)]]) { o[0] = exp(a[0]); }
