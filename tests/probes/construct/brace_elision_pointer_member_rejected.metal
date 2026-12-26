// EXPECT: error used as a value
// The elided braces give a pointer to the float member of the nested struct, which Apple refuses too.
struct PP { device float* p; float c; }; struct OP { PP q; float c; };
kernel void k(device float* out [[buffer(0)]]) { OP o{out,out,1.0f}; out[0]=o.c; }
