// EXPECT: error const
// Writing through a const device pointer to array<T, N> is refused.
#include <metal_stdlib>
using namespace metal;
kernel void k(const device array<uint, 1>* b [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    (*b)[i] = 1u;
}
