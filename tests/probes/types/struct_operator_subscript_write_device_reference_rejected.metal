// EXPECT: error this returns a place outside
// Refs #470: a device T& return; Apple accepts it, mslc diagnoses it rather than writing onto a copy.
struct S { device float* p; device float& operator[](int i) thread { return p[i]; } };
kernel void struct_operator_subscript_write_device_reference_rejected(device float* out [[buffer(0)]]) { S a = {out}; a[1] = 9.0f; }
