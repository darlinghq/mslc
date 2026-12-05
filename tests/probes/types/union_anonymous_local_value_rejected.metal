// EXPECT: error has an anonymous union
// A value of a struct with a union has no byte storage to alias, so a local is refused.
struct U { union { float f; uint u; }; };
kernel void k(device uint* out [[buffer(0)]]) {
    U u;
    u.f = 1.0f;
    out[0] = u.u;
}
