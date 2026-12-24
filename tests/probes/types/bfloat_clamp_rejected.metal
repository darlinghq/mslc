// EXPECT: error clamp takes no bfloat vector
// Apple: no matching function for a bfloat vector (MSL 6 names half and float only).
kernel void k(device bfloat3* a [[buffer(0)]], device float3* o [[buffer(1)]]) { o[0] = float3(clamp(a[0], a[1], a[2])); }
