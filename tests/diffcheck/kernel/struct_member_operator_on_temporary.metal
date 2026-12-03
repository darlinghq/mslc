// RUN: grid=16 local=8 cases=3
// A non-const member operator or function called on a prvalue (a + a + a, ++(++a), make(3.0).bump(1.5)):
// it changes a temporary, never the variable it was copied from; compared with Apple by value.
#include <metal_stdlib>
using namespace metal;
struct A { float x;
  A operator+(A o) { x += 100.0; return A{x + o.x}; }
  A operator++() { x += 1.0; return *this; }
  float bump(float d) { x += d; return x; }
  A twice() { x *= 2.0; return *this; }
};
A make(float v) { return A{v}; }
kernel void k(device float* r [[buffer(0)]], uint g [[thread_position_in_grid]]) {
  A a{float(g)}; A b{2.0};
  r[g*8+0] = (a + a + a).x;
  r[g*8+1] = a.x;
  A c = ++(++a);
  r[g*8+2] = c.x; r[g*8+3] = a.x;
  r[g*8+4] = make(3.0).bump(1.5);
  r[g*8+5] = make(3.0).twice().twice().x;
  r[g*8+6] = A{5.0}.bump(2.0);
  r[g*8+7] = (a + b + b + b).x;
}
