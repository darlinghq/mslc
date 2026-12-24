// EXPECT: error sqrt takes no bfloat vector
// Apple: no matching function for a bfloat vector (MSL 6 names half and float only).
kernel void k(device bfloat3* a [[buffer(0)]], device float3* o [[buffer(1)]]) { o[0] = sqrt(a[0]); }
