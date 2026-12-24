// EXPECT: valid
//
// A helper's device and constant pointer parameters are variables of the helper: =, +=, -=, ++, -- and *p++
// move them (Apple accepts all of these; checked on macOS 27.3, Apple M2).
#include <metal_stdlib>
using namespace metal;
float walk(const device float *p, const device float *e) { float s = 0.0f; for (; p < e; p++) s += *p; return s; }
float moved(const device float *p, int n) { p += 3; p -= 1; --p; float s = 0.0f; while (n--) s += *p++; return s; }
float pick(constant float *p, constant float *q, bool b) { p = b ? q : p + 2; return *p; }
void fill(device float *p, int n) { for (int j = 0; j < n; ++j) { *p = j; p++; } p = nullptr; }
kernel void pointer_parameter_reassigned(device float *out [[buffer(0)]], const device float *in [[buffer(1)]],
    constant float *c [[buffer(2)]])
{
    out[0] = walk(in, in + 4) + moved(in, 2) + pick(c, c + 4, true);
    fill(out, 4);
}
