// EXPECT: error dot takes no bfloat vector
// Apple: no matching function for a bfloat vector (MSL 6 names half and float only).
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]]) { o[0] = dot(bfloat3(bfloat(o[0])), bfloat3(bfloat(o[1]))); }
